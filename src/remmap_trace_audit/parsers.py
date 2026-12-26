"""Auto-detecting offline parsers for OTLP GenAI (JSON & Protobuf), OpenInference, Langfuse, LangSmith, Jaeger, Datadog, CrewAI, and AutoGen traces."""

from __future__ import annotations

import gzip
import json
from datetime import datetime
from pathlib import Path
from typing import Any

from .model import TokenUsage, Trace, TraceSpan
from .otlp_protobuf import decode_otlp_protobuf

SUPPORTED_FORMATS = (
    "otlp",
    "otlp-protobuf",
    "openinference",
    "langfuse",
    "langsmith",
    "jaeger",
    "datadog",
    "crewai",
    "autogen",
)


def _to_int(val: Any) -> int:
    if val is None or isinstance(val, bool):
        return 0
    try:
        return int(float(val))
    except (ValueError, TypeError):
        return 0


def _to_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        return float(val)
    except (ValueError, TypeError):
        return None


def _parse_timestamp_ms(val: Any) -> float | None:
    """Parse Unix nano/micro/milli/sec or ISO-8601 timestamp into milliseconds."""
    if val is None or val == "":
        return None
    if isinstance(val, (int, float)):
        num = float(val)
    elif isinstance(val, str):
        s = val.strip()
        if not s:
            return None
        if s.isdigit():
            num = float(s)
        else:
            try:
                iso = s.replace("Z", "+00:00")
                dt = datetime.fromisoformat(iso)
                return dt.timestamp() * 1000.0
            except ValueError:
                try:
                    num = float(s)
                except ValueError:
                    return None
    else:
        return None

    if num > 1e17:  # nanoseconds
        return num / 1e6
    if num > 1e14:  # microseconds
        return num / 1e3
    if num > 1e11:  # milliseconds
        return num
    if num > 1e8:  # seconds
        return num * 1000.0
    return num


def _stringify(val: Any) -> str | None:
    if val is None:
        return None
    if isinstance(val, str):
        return val
    try:
        return json.dumps(val, ensure_ascii=False, sort_keys=True)
    except (TypeError, ValueError):
        return str(val)


def _decode_otlp_value(val: Any) -> Any:
    if not isinstance(val, dict):
        return val
    if "stringValue" in val:
        return val["stringValue"]
    if "intValue" in val:
        return _to_int(val["intValue"])
    if "doubleValue" in val:
        return _to_float(val["doubleValue"])
    if "boolValue" in val:
        return bool(val["boolValue"])
    if "arrayValue" in val:
        arr = val["arrayValue"].get("values", []) if isinstance(val["arrayValue"], dict) else []
        return [_decode_otlp_value(v) for v in arr]
    if "kvlistValue" in val:
        kvs = val["kvlistValue"].get("values", []) if isinstance(val["kvlistValue"], dict) else []
        return {kv.get("key", ""): _decode_otlp_value(kv.get("value")) for kv in kvs if isinstance(kv, dict)}
    return val


def _decode_otlp_attrs(raw_attrs: Any) -> dict[str, Any]:
    if isinstance(raw_attrs, dict):
        return {str(k): _decode_otlp_value(v) for k, v in raw_attrs.items()}
    if isinstance(raw_attrs, list):
        out: dict[str, Any] = {}
        for item in raw_attrs:
            if isinstance(item, dict) and "key" in item:
                out[str(item["key"])] = _decode_otlp_value(item.get("value"))
        return out
    return {}


def _extract_messages_text(messages: Any) -> tuple[str | None, str | None]:
    """Extract (system_prompt, combined_input_text) from message list/dict."""
    if not isinstance(messages, list):
        return None, _stringify(messages)
    sys_parts: list[str] = []
    all_parts: list[str] = []
    for msg in messages:
        if isinstance(msg, dict):
            role = str(msg.get("role", msg.get("type", ""))).lower()
            content = msg.get("content", msg.get("text", msg.get("message", "")))
            content_str = _stringify(content) or ""
            if role in ("system", "developer"):
                sys_parts.append(content_str)
            all_parts.append(f"{role}: {content_str}" if role else content_str)
        elif isinstance(msg, str):
            all_parts.append(msg)
    return ("\n".join(sys_parts) if sys_parts else None), ("\n".join(all_parts) if all_parts else None)


def _detect_record_format(obj: Any) -> str | None:
    if isinstance(obj, dict):
        if "resourceSpans" in obj or "scopeSpans" in obj:
            return "otlp"
        # Jaeger JSON trace envelope or trace object
        if "traceID" in obj and isinstance(obj.get("spans"), list):
            return "jaeger"
        if "data" in obj and isinstance(obj["data"], list) and obj["data"]:
            first = obj["data"][0]
            if isinstance(first, dict) and "traceID" in first and isinstance(first.get("spans"), list):
                return "jaeger"
            if isinstance(first, dict) and first.get("type") == "span" and isinstance(first.get("attributes"), dict):
                dd_attrs = first["attributes"]
                if "span_kind" in dd_attrs or "start_ns" in dd_attrs or ("meta" in dd_attrs and "metrics" in dd_attrs):
                    return "datadog"
            return _detect_record_format(first)
        # Datadog APM traces: {"traces": [[{...}]]} or flat span with resource+service/meta
        if "traces" in obj and isinstance(obj["traces"], list) and obj["traces"] and isinstance(obj["traces"][0], list):
            return "datadog"
        if "traces" in obj or "observations" in obj:
            return "langfuse"
        if "spans" in obj and isinstance(obj["spans"], list) and obj["spans"] and isinstance(obj["spans"][0], dict):
            s0 = obj["spans"][0]
            if ("resource" in s0 and "service" in s0) or ("meta" in s0 and "metrics" in s0):
                return "datadog"
        if obj.get("type") == "span" and isinstance(obj.get("attributes"), dict):
            dd_attrs = obj["attributes"]
            if "span_kind" in dd_attrs or "start_ns" in dd_attrs or ("meta" in dd_attrs and "metrics" in dd_attrs):
                return "datadog"
        if ("resource" in obj and "service" in obj and ("trace_id" in obj or "span_id" in obj or "meta" in obj)) or (
            "meta" in obj and "metrics" in obj and ("trace_id" in obj or "span_id" in obj or "start_ns" in obj)
        ):
            return "datadog"
        # LangSmith
        if "run_type" in obj and ("trace_id" in obj or "id" in obj or "parent_run_id" in obj or "prompt_tokens" in obj):
            return "langsmith"
        # CrewAI
        if any(k in obj for k in ("crew_id", "crew_name", "tasks_output", "agent_steps")) or (
            ("role" in obj or "agent" in obj)
            and any(k in obj for k in ("task", "task_name", "tool_input", "observation", "thought", "delegated_to", "coworker", "token_usage"))
        ):
            return "crewai"
        # AutoGen
        if (
            any(k in obj for k in ("chat_history", "conversation_id", "invocation_id", "wrapper_id"))
            or ("sender" in obj and "recipient" in obj)
            or ("source_name" in obj and ("target_name" in obj or "content" in obj))
            or ("session_id" in obj and ("messages" in obj or "events" in obj))
        ):
            return "autogen"
        # OpenInference
        attrs = _decode_otlp_attrs(obj.get("attributes")) if "attributes" in obj else {}
        if (
            "openinference.span.kind" in attrs
            or "openinference.span.kind" in obj
            or "llm.model_name" in attrs
            or "llm.token_count.prompt" in attrs
            or ("context" in obj and isinstance(obj["context"], dict) and "span_id" in obj["context"])
        ):
            return "openinference"
        if (
            any(k.startswith("gen_ai.") for k in attrs)
            or ("traceId" in obj and ("spanId" in obj or "startTimeUnixNano" in obj))
        ):
            return "otlp"
        if "type" in obj and str(obj.get("type", "")).upper() in ("GENERATION", "SPAN", "EVENT") and (
            "traceId" in obj or "usageDetails" in obj or "usage" in obj
        ):
            return "langfuse"
    elif isinstance(obj, list) and obj:
        for item in obj[:10]:
            fmt = _detect_record_format(item)
            if fmt:
                return fmt
    return None


def _parse_otlp_span(
    sp: dict[str, Any],
    source_file: str,
    source_line: int | None,
    resource_attrs: dict[str, Any],
) -> TraceSpan:
    attrs = _decode_otlp_attrs(sp.get("attributes"))
    trace_id = str(sp.get("traceId") or sp.get("trace_id") or "unknown-trace")
    span_id = str(sp.get("spanId") or sp.get("span_id") or "unknown-span")
    parent_id = sp.get("parentSpanId") or sp.get("parent_span_id") or None
    if parent_id == "":
        parent_id = None
    name = str(sp.get("name") or attrs.get("gen_ai.operation.name") or "span")

    start_ms = _parse_timestamp_ms(sp.get("startTimeUnixNano") or sp.get("start_time"))
    end_ms = _parse_timestamp_ms(sp.get("endTimeUnixNano") or sp.get("end_time"))

    status_obj = sp.get("status") or {}
    status_code = status_obj.get("code") if isinstance(status_obj, dict) else status_obj
    status_msg = status_obj.get("message") if isinstance(status_obj, dict) else None
    if str(status_code).upper() in ("STATUS_CODE_ERROR", "ERROR", "2") or attrs.get("error.type"):
        status = "error"
        error_msg = str(status_msg or attrs.get("error.message") or attrs.get("error.type") or "span error")
    else:
        status = "ok"
        error_msg = None

    model = attrs.get("gen_ai.response.model") or attrs.get("gen_ai.request.model") or attrs.get("llm.model_name")
    provider = attrs.get("gen_ai.system") or attrs.get("gen_ai.provider.name") or resource_attrs.get("service.name")
    tool_name = attrs.get("gen_ai.tool.name") or attrs.get("tool.name")
    op_name = str(attrs.get("gen_ai.operation.name") or "").lower()

    if tool_name or op_name in ("execute_tool", "tool", "call_tool"):
        kind = "tool"
    elif model or op_name in ("chat", "text_completion", "generate_content", "embeddings", "llm"):
        kind = "embedding" if op_name == "embeddings" else "llm"
    elif op_name in ("invoke_agent", "create_agent", "agent"):
        kind = "agent"
    else:
        kind = "unknown"

    usage = TokenUsage(
        input_tokens=_to_int(
            attrs.get("gen_ai.usage.input_tokens")
            or attrs.get("gen_ai.usage.prompt_tokens")
            or attrs.get("llm.token_count.prompt")
        ),
        output_tokens=_to_int(
            attrs.get("gen_ai.usage.output_tokens")
            or attrs.get("gen_ai.usage.completion_tokens")
            or attrs.get("llm.token_count.completion")
        ),
        cache_read_tokens=_to_int(
            attrs.get("gen_ai.usage.cache_read.input_tokens")
            or attrs.get("gen_ai.usage.cache_read_input_tokens")
            or attrs.get("gen_ai.usage.prompt_tokens_details.cached_tokens")
        ),
        cache_write_tokens=_to_int(
            attrs.get("gen_ai.usage.cache_creation.input_tokens")
            or attrs.get("gen_ai.usage.cache_creation_input_tokens")
        ),
        total_tokens=_to_int(attrs.get("gen_ai.usage.total_tokens")),
    )

    system_prompt = _stringify(
        attrs.get("gen_ai.system_instructions")
        or (attrs.get("gen_ai.prompt.0.content") if attrs.get("gen_ai.prompt.0.role") == "system" else None)
    )
    input_parts: list[str] = []
    output_parts: list[str] = []

    if attrs.get("gen_ai.prompt"):
        input_parts.append(_stringify(attrs["gen_ai.prompt"]) or "")
    if attrs.get("gen_ai.input.messages"):
        sp_txt, inp_txt = _extract_messages_text(attrs["gen_ai.input.messages"])
        if sp_txt and not system_prompt:
            system_prompt = sp_txt
        if inp_txt:
            input_parts.append(inp_txt)
    if attrs.get("gen_ai.completion"):
        output_parts.append(_stringify(attrs["gen_ai.completion"]) or "")
    if attrs.get("gen_ai.output.messages"):
        _, out_txt = _extract_messages_text(attrs["gen_ai.output.messages"])
        if out_txt:
            output_parts.append(out_txt)

    for ev in sp.get("events") or []:
        if not isinstance(ev, dict):
            continue
        ev_name = str(ev.get("name") or "").lower()
        ev_attrs = _decode_otlp_attrs(ev.get("attributes"))
        if ev_name == "gen_ai.system.message":
            c = _stringify(ev_attrs.get("content") or ev_attrs.get("gen_ai.prompt"))
            if c:
                system_prompt = (system_prompt + "\n" + c) if system_prompt else c
                input_parts.append(f"system: {c}")
        elif ev_name in ("gen_ai.content.prompt", "gen_ai.user.message"):
            c = _stringify(ev_attrs.get("gen_ai.prompt") or ev_attrs.get("content"))
            if c:
                input_parts.append(c)
        elif ev_name in ("gen_ai.content.completion", "gen_ai.assistant.message", "gen_ai.choice"):
            c = _stringify(ev_attrs.get("gen_ai.completion") or ev_attrs.get("content") or ev_attrs.get("message"))
            if c:
                output_parts.append(c)
        elif ev_name == "gen_ai.tool.message":
            c = _stringify(ev_attrs.get("content") or ev_attrs.get("result"))
            if c:
                output_parts.append(c)
        elif ev_name == "exception":
            status = "error"
            if not error_msg:
                error_msg = str(ev_attrs.get("exception.message") or ev_attrs.get("exception.type") or "exception")

    tool_args = _stringify(
        attrs.get("gen_ai.tool.call.arguments") or attrs.get("tool.parameters") or attrs.get("gen_ai.tool.arguments")
    )
    tool_out = _stringify(
        attrs.get("gen_ai.tool.call.result") or attrs.get("tool.output") or attrs.get("gen_ai.tool.result")
    )
    if kind == "tool" and not tool_out and output_parts:
        tool_out = "\n".join(output_parts)

    reported_cost = _to_float(attrs.get("gen_ai.usage.cost") or attrs.get("llm.cost.total"))

    return TraceSpan(
        trace_id=trace_id,
        span_id=span_id,
        name=name,
        kind=kind,
        parent_id=str(parent_id) if parent_id is not None else None,
        start_ms=start_ms,
        end_ms=end_ms,
        status=status,
        error_message=error_msg,
        model=str(model) if model else None,
        provider=str(provider) if provider else None,
        tool_name=str(tool_name) if tool_name else (name if kind == "tool" else None),
        tool_arguments=tool_args,
        tool_output=tool_out,
        system_prompt=system_prompt,
        input_text="\n".join(p for p in input_parts if p) or None,
        output_text="\n".join(p for p in output_parts if p) or None,
        usage=usage,
        reported_cost_usd=reported_cost,
        source_file=source_file,
        source_line=source_line,
        source_format="otlp",
        attributes=attrs,
    )


def _parse_otlp_payload(obj: Any, source_file: str, source_line: int | None) -> list[TraceSpan]:
    spans: list[TraceSpan] = []
    if isinstance(obj, dict) and "resourceSpans" in obj:
        for rs in obj.get("resourceSpans") or []:
            if not isinstance(rs, dict):
                continue
            res_attrs = _decode_otlp_attrs((rs.get("resource") or {}).get("attributes"))
            for ss in rs.get("scopeSpans") or rs.get("instrumentationLibrarySpans") or []:
                if not isinstance(ss, dict):
                    continue
                for sp in ss.get("spans") or []:
                    if isinstance(sp, dict):
                        spans.append(_parse_otlp_span(sp, source_file, source_line, res_attrs))
    elif isinstance(obj, dict) and "scopeSpans" in obj:
        for ss in obj.get("scopeSpans") or []:
            if isinstance(ss, dict):
                for sp in ss.get("spans") or []:
                    if isinstance(sp, dict):
                        spans.append(_parse_otlp_span(sp, source_file, source_line, {}))
    elif isinstance(obj, list):
        for item in obj:
            spans.extend(_parse_otlp_payload(item, source_file, source_line))
    elif isinstance(obj, dict):
        spans.append(_parse_otlp_span(obj, source_file, source_line, {}))
    return spans


def _parse_openinference_span(sp: dict[str, Any], source_file: str, source_line: int | None) -> TraceSpan:
    attrs = _decode_otlp_attrs(sp.get("attributes")) if "attributes" in sp else {}
    merged = {**sp, **attrs}
    ctx = sp.get("context") if isinstance(sp.get("context"), dict) else {}
    trace_id = str(ctx.get("trace_id") or sp.get("trace_id") or sp.get("traceId") or "unknown-trace")
    span_id = str(ctx.get("span_id") or sp.get("span_id") or sp.get("spanId") or "unknown-span")
    parent_id = sp.get("parent_id") or sp.get("parent_span_id") or ctx.get("parent_id") or None
    if parent_id == "":
        parent_id = None
    name = str(sp.get("name") or merged.get("tool.name") or "span")

    raw_kind = str(merged.get("openinference.span.kind") or "").lower()
    kind_map = {
        "llm": "llm",
        "tool": "tool",
        "agent": "agent",
        "chain": "chain",
        "retriever": "retriever",
        "embedding": "embedding",
        "reranker": "retriever",
        "guardrail": "chain",
    }
    kind = kind_map.get(raw_kind, "unknown")

    model = merged.get("llm.model_name") or merged.get("embedding.model_name")
    if kind == "unknown" and model:
        kind = "llm"
    tool_name = merged.get("tool.name") or (name if kind == "tool" else None)
    if kind == "unknown" and merged.get("tool.name"):
        kind = "tool"

    start_ms = _parse_timestamp_ms(sp.get("start_time") or sp.get("start_time_unix_nano"))
    end_ms = _parse_timestamp_ms(sp.get("end_time") or sp.get("end_time_unix_nano"))

    status_obj = sp.get("status")
    status_code = str(
        sp.get("status_code")
        or (status_obj.get("status_code", "") if isinstance(status_obj, dict) else "")
    ).upper()
    status_msg = sp.get("status_message") or (
        status_obj.get("description") if isinstance(status_obj, dict) else None
    )
    if status_code in ("ERROR", "STATUS_CODE_ERROR", "2") or sp.get("error"):
        status = "error"
        error_msg = str(status_msg or sp.get("error") or "span error")
    else:
        status = "ok"
        error_msg = None

    usage = TokenUsage(
        input_tokens=_to_int(merged.get("llm.token_count.prompt")),
        output_tokens=_to_int(merged.get("llm.token_count.completion")),
        cache_read_tokens=_to_int(
            merged.get("llm.token_count.prompt_details.cache_read")
            or merged.get("llm.token_count.cache_read")
        ),
        cache_write_tokens=_to_int(
            merged.get("llm.token_count.prompt_details.cache_write")
            or merged.get("llm.token_count.cache_write")
        ),
        total_tokens=_to_int(merged.get("llm.token_count.total")),
    )

    sys_parts: list[str] = []
    inp_parts: list[str] = []
    idx = 0
    while f"llm.input_messages.{idx}.message.content" in merged or f"llm.input_messages.{idx}.message.role" in merged:
        role = str(merged.get(f"llm.input_messages.{idx}.message.role") or "").lower()
        content = _stringify(merged.get(f"llm.input_messages.{idx}.message.content")) or ""
        if role in ("system", "developer"):
            sys_parts.append(content)
        inp_parts.append(f"{role}: {content}" if role else content)
        idx += 1

    if not inp_parts and merged.get("input.value") is not None:
        inp_parts.append(_stringify(merged.get("input.value")) or "")

    out_parts: list[str] = []
    oidx = 0
    while f"llm.output_messages.{oidx}.message.content" in merged:
        out_parts.append(_stringify(merged.get(f"llm.output_messages.{oidx}.message.content")) or "")
        oidx += 1
    if not out_parts and merged.get("output.value") is not None:
        out_parts.append(_stringify(merged.get("output.value")) or "")

    tool_args = _stringify(merged.get("tool.parameters") or (merged.get("input.value") if kind == "tool" else None))
    tool_out = _stringify(merged.get("output.value") if kind == "tool" else None)

    return TraceSpan(
        trace_id=trace_id,
        span_id=span_id,
        name=name,
        kind=kind,
        parent_id=str(parent_id) if parent_id is not None else None,
        start_ms=start_ms,
        end_ms=end_ms,
        status=status,
        error_message=error_msg,
        model=str(model) if model else None,
        provider=str(merged.get("llm.provider")) if merged.get("llm.provider") else None,
        tool_name=str(tool_name) if tool_name else None,
        tool_arguments=tool_args,
        tool_output=tool_out,
        system_prompt="\n".join(sys_parts) if sys_parts else None,
        input_text="\n".join(p for p in inp_parts if p) or None,
        output_text="\n".join(p for p in out_parts if p) or None,
        usage=usage,
        reported_cost_usd=_to_float(merged.get("llm.cost.total")),
        source_file=source_file,
        source_line=source_line,
        source_format="openinference",
        attributes=attrs,
    )


def _parse_langfuse_observation(
    obs: dict[str, Any],
    source_file: str,
    source_line: int | None,
    default_trace_id: str | None = None,
) -> TraceSpan:
    trace_id = str(obs.get("traceId") or obs.get("trace_id") or default_trace_id or obs.get("id") or "unknown-trace")
    span_id = str(obs.get("id") or obs.get("observationId") or "unknown-span")
    parent_id = obs.get("parentObservationId") or obs.get("parent_observation_id") or None
    if parent_id == "":
        parent_id = None
    name = str(obs.get("name") or obs.get("type") or "observation")
    raw_type = str(obs.get("type") or "").upper()
    model = obs.get("model")
    meta = obs.get("metadata") if isinstance(obs.get("metadata"), dict) else {}

    if raw_type == "GENERATION" or model:
        kind = "llm"
    elif "tool" in name.lower() or meta.get("tool_name"):
        kind = "tool"
    elif raw_type == "SPAN":
        kind = "chain"
    elif raw_type == "EVENT":
        kind = "unknown"
    else:
        kind = "agent" if raw_type == "TRACE" else "unknown"

    level = str(obs.get("level") or "").upper()
    status_msg = obs.get("statusMessage") or obs.get("error")
    if level == "ERROR" or obs.get("error"):
        status = "error"
        error_msg = str(status_msg or "Langfuse error observation")
    else:
        status = "ok"
        error_msg = None

    usage_obj = obs.get("usageDetails") or obs.get("usage") or {}
    if not isinstance(usage_obj, dict):
        usage_obj = {}
    usage = TokenUsage(
        input_tokens=_to_int(usage_obj.get("input") or usage_obj.get("promptTokens") or usage_obj.get("input_tokens")),
        output_tokens=_to_int(usage_obj.get("output") or usage_obj.get("completionTokens") or usage_obj.get("output_tokens")),
        cache_read_tokens=_to_int(
            usage_obj.get("cache_read_input_tokens")
            or usage_obj.get("input_cache_read")
            or usage_obj.get("cached_tokens")
        ),
        cache_write_tokens=_to_int(
            usage_obj.get("cache_creation_input_tokens") or usage_obj.get("input_cache_creation")
        ),
        total_tokens=_to_int(usage_obj.get("total") or usage_obj.get("totalTokens")),
    )

    raw_input = obs.get("input")
    sys_prompt: str | None = None
    inp_text: str | None = None
    if isinstance(raw_input, list):
        sys_prompt, inp_text = _extract_messages_text(raw_input)
    elif isinstance(raw_input, dict) and isinstance(raw_input.get("messages"), list):
        sys_prompt, inp_text = _extract_messages_text(raw_input["messages"])
    else:
        inp_text = _stringify(raw_input)

    out_text = _stringify(obs.get("output"))
    tool_name = meta.get("tool_name") or (name if kind == "tool" else None)

    cost_details = obs.get("costDetails")
    reported_cost = _to_float(
        obs.get("calculatedTotalCost")
        or obs.get("totalCost")
        or (cost_details.get("total") if isinstance(cost_details, dict) else None)
    )

    lat_s = _to_float(obs.get("latency"))
    dur_ms = lat_s * 1000.0 if lat_s is not None and not obs.get("endTime") else None

    return TraceSpan(
        trace_id=trace_id,
        span_id=span_id,
        name=name,
        kind=kind,
        parent_id=str(parent_id) if parent_id is not None else None,
        start_ms=_parse_timestamp_ms(obs.get("startTime") or obs.get("timestamp")),
        end_ms=_parse_timestamp_ms(obs.get("endTime")),
        duration_ms=dur_ms,
        status=status,
        error_message=error_msg,
        model=str(model) if model else None,
        tool_name=str(tool_name) if tool_name else None,
        tool_arguments=inp_text if kind == "tool" else None,
        tool_output=out_text if kind == "tool" else None,
        system_prompt=sys_prompt,
        input_text=inp_text,
        output_text=out_text,
        usage=usage,
        reported_cost_usd=reported_cost,
        source_file=source_file,
        source_line=source_line,
        source_format="langfuse",
        attributes=meta,
    )


def _parse_langfuse_payload(obj: Any, source_file: str, source_line: int | None) -> list[TraceSpan]:
    spans: list[TraceSpan] = []
    if isinstance(obj, dict):
        if "data" in obj and isinstance(obj["data"], list):
            return _parse_langfuse_payload(obj["data"], source_file, source_line)
        traces_list = obj.get("traces") or []
        obs_list = obj.get("observations") or []
        seen_ids: set[str] = set()
        if isinstance(traces_list, list):
            for tr in traces_list:
                if not isinstance(tr, dict):
                    continue
                tid = str(tr.get("id") or "unknown-trace")
                nested_obs = tr.get("observations")
                if isinstance(nested_obs, list) and nested_obs:
                    for o in nested_obs:
                        if isinstance(o, dict):
                            sp = _parse_langfuse_observation(o, source_file, source_line, default_trace_id=tid)
                            seen_ids.add(sp.span_id)
                            spans.append(sp)
                elif not obs_list:
                    sp = _parse_langfuse_observation(
                        {**tr, "type": "TRACE", "traceId": tid}, source_file, source_line, default_trace_id=tid
                    )
                    seen_ids.add(sp.span_id)
                    spans.append(sp)
        if isinstance(obs_list, list):
            for o in obs_list:
                if isinstance(o, dict):
                    sp = _parse_langfuse_observation(o, source_file, source_line)
                    if sp.span_id not in seen_ids:
                        seen_ids.add(sp.span_id)
                        spans.append(sp)
        if not traces_list and not obs_list:
            spans.append(_parse_langfuse_observation(obj, source_file, source_line))
    elif isinstance(obj, list):
        for item in obj:
            spans.extend(_parse_langfuse_payload(item, source_file, source_line))
    return spans


def _parse_langsmith_run(run: dict[str, Any], source_file: str, source_line: int | None) -> TraceSpan:
    trace_id = str(run.get("trace_id") or run.get("id") or "unknown-trace")
    span_id = str(run.get("id") or "unknown-span")
    parent_id = run.get("parent_run_id") or None
    if parent_id == "":
        parent_id = None
    name = str(run.get("name") or run.get("run_type") or "run")
    raw_kind = str(run.get("run_type") or "").lower()
    kind_map = {
        "llm": "llm",
        "chat_model": "llm",
        "tool": "tool",
        "chain": "chain",
        "agent": "agent",
        "retriever": "retriever",
        "embedding": "embedding",
        "prompt": "chain",
    }
    kind = kind_map.get(raw_kind, "unknown")

    extra = run.get("extra") if isinstance(run.get("extra"), dict) else {}
    meta = extra.get("metadata") if isinstance(extra.get("metadata"), dict) else {}
    inv = extra.get("invocation_params") if isinstance(extra.get("invocation_params"), dict) else {}
    model = (
        meta.get("ls_model_name")
        or inv.get("model_name")
        or inv.get("model")
        or run.get("model")
    )
    provider = meta.get("ls_provider") or inv.get("_type")

    prompt_details = run.get("prompt_token_details") if isinstance(run.get("prompt_token_details"), dict) else {}
    usage = TokenUsage(
        input_tokens=_to_int(run.get("prompt_tokens") or run.get("input_tokens")),
        output_tokens=_to_int(run.get("completion_tokens") or run.get("output_tokens")),
        cache_read_tokens=_to_int(prompt_details.get("cache_read") or prompt_details.get("cached_tokens")),
        cache_write_tokens=_to_int(prompt_details.get("cache_creation")),
        total_tokens=_to_int(run.get("total_tokens")),
    )

    err = run.get("error")
    status = "error" if err else "ok"
    error_msg = str(err) if err else None

    raw_inputs = run.get("inputs")
    sys_prompt: str | None = None
    inp_text: str | None = None
    if isinstance(raw_inputs, dict) and isinstance(raw_inputs.get("messages"), list):
        msgs = raw_inputs["messages"]
        if msgs and isinstance(msgs[0], list):
            msgs = msgs[0]
        sys_prompt, inp_text = _extract_messages_text(msgs)
    else:
        inp_text = _stringify(raw_inputs)

    out_text = _stringify(run.get("outputs"))
    tool_name = name if kind == "tool" else None

    return TraceSpan(
        trace_id=trace_id,
        span_id=span_id,
        name=name,
        kind=kind,
        parent_id=str(parent_id) if parent_id is not None else None,
        start_ms=_parse_timestamp_ms(run.get("start_time")),
        end_ms=_parse_timestamp_ms(run.get("end_time")),
        status=status,
        error_message=error_msg,
        model=str(model) if model else None,
        provider=str(provider) if provider else None,
        tool_name=tool_name,
        tool_arguments=inp_text if kind == "tool" else None,
        tool_output=out_text if kind == "tool" else None,
        system_prompt=sys_prompt,
        input_text=inp_text,
        output_text=out_text,
        usage=usage,
        reported_cost_usd=_to_float(run.get("total_cost")),
        source_file=source_file,
        source_line=source_line,
        source_format="langsmith",
        attributes=meta,
    )


def _parse_jaeger_tags(raw_tags: Any) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if isinstance(raw_tags, list):
        for item in raw_tags:
            if isinstance(item, dict) and "key" in item:
                out[str(item["key"])] = item.get("value")
    elif isinstance(raw_tags, dict):
        out.update(raw_tags)
    return out


def _parse_jaeger_payload(obj: Any, source_file: str, source_line: int | None) -> list[TraceSpan]:
    traces_raw: list[dict[str, Any]] = []
    if isinstance(obj, dict):
        if isinstance(obj.get("data"), list):
            traces_raw = [t for t in obj["data"] if isinstance(t, dict)]
        elif isinstance(obj.get("spans"), list):
            traces_raw = [obj]
    elif isinstance(obj, list):
        traces_raw = [t for t in obj if isinstance(t, dict)]

    spans: list[TraceSpan] = []
    for tr in traces_raw:
        processes = tr.get("processes") if isinstance(tr.get("processes"), dict) else {}
        for idx, sp in enumerate(tr.get("spans") or []):
            if not isinstance(sp, dict):
                continue
            tags = _parse_jaeger_tags(sp.get("tags"))
            proc = processes.get(sp.get("processID"), {}) if isinstance(processes, dict) else {}
            service_name = proc.get("serviceName") if isinstance(proc, dict) else None
            if service_name and "service.name" not in tags:
                tags["service.name"] = service_name

            parent_id: str | None = None
            for ref in sp.get("references") or []:
                if isinstance(ref, dict) and ref.get("refType") in ("CHILD_OF", "FOLLOWS_FROM") and ref.get("spanID"):
                    parent_id = str(ref["spanID"])
                    break

            start_us = _to_float(sp.get("startTime"))
            dur_us = _to_float(sp.get("duration"))
            start_ms = start_us / 1000.0 if start_us is not None else None
            dur_ms = dur_us / 1000.0 if dur_us is not None else None
            end_ms = (start_ms + dur_ms) if (start_ms is not None and dur_ms is not None) else None

            # Merge log fields for errors / prompts / completions
            log_error: str | None = None
            for lg in sp.get("logs") or []:
                if not isinstance(lg, dict):
                    continue
                lfields = _parse_jaeger_tags(lg.get("fields"))
                if lfields.get("event") == "error" or "error.object" in lfields or "message" in lfields:
                    if not log_error and (lfields.get("event") == "error" or tags.get("error") in (True, "true", 1)):
                        log_error = _stringify(lfields.get("message") or lfields.get("error.object"))
                for lk, lv in lfields.items():
                    if lk.startswith(("gen_ai.", "llm.", "tool.", "mcp.")):
                        tags.setdefault(lk, lv)

            is_err = tags.get("error") in (True, "true", "True", 1) or str(tags.get("otel.status_code", "")).upper() == "ERROR"
            status = "error" if is_err else "ok"
            error_msg = _stringify(tags.get("error.message") or tags.get("otel.status_description") or log_error) if is_err else None

            model = tags.get("gen_ai.response.model") or tags.get("gen_ai.request.model") or tags.get("llm.model_name") or tags.get("model")
            tool_name = tags.get("gen_ai.tool.name") or tags.get("tool.name")
            op_name = str(tags.get("gen_ai.operation.name") or tags.get("openinference.span.kind") or "").lower()
            name = str(sp.get("operationName") or tool_name or f"jaeger-span-{idx}")

            if tool_name or op_name in ("tool", "execute_tool", "call_tool"):
                kind = "tool"
            elif model or op_name in ("llm", "chat", "text_completion", "generate_content"):
                kind = "llm"
            elif op_name in ("agent", "invoke_agent"):
                kind = "agent"
            else:
                kind = "unknown"

            usage = TokenUsage(
                input_tokens=_to_int(
                    tags.get("gen_ai.usage.input_tokens")
                    or tags.get("gen_ai.usage.prompt_tokens")
                    or tags.get("llm.token_count.prompt")
                ),
                output_tokens=_to_int(
                    tags.get("gen_ai.usage.output_tokens")
                    or tags.get("gen_ai.usage.completion_tokens")
                    or tags.get("llm.token_count.completion")
                ),
                cache_read_tokens=_to_int(tags.get("gen_ai.usage.cache_read.input_tokens") or tags.get("llm.token_count.prompt_details.cache_read")),
                cache_write_tokens=_to_int(tags.get("gen_ai.usage.cache_creation.input_tokens")),
            )

            spans.append(
                TraceSpan(
                    trace_id=str(sp.get("traceID") or tr.get("traceID") or "jaeger-trace"),
                    span_id=str(sp.get("spanID") or f"jaeger-span-{idx}"),
                    name=name,
                    kind=kind,
                    parent_id=parent_id,
                    start_ms=start_ms,
                    end_ms=end_ms,
                    duration_ms=dur_ms,
                    status=status,
                    error_message=error_msg,
                    model=str(model) if model else None,
                    provider=str(tags.get("gen_ai.system") or service_name or "") or None,
                    tool_name=str(tool_name) if tool_name else (name if kind == "tool" else None),
                    tool_arguments=_stringify(tags.get("gen_ai.tool.call.arguments") or tags.get("tool.parameters") or tags.get("tool.arguments")),
                    tool_output=_stringify(tags.get("gen_ai.tool.call.result") or tags.get("tool.output")),
                    system_prompt=_stringify(tags.get("gen_ai.system_instructions") or tags.get("system_prompt")),
                    input_text=_stringify(tags.get("gen_ai.prompt") or tags.get("input.value") or tags.get("input")),
                    output_text=_stringify(tags.get("gen_ai.completion") or tags.get("output.value") or tags.get("output")),
                    usage=usage,
                    reported_cost_usd=_to_float(tags.get("gen_ai.usage.cost") or tags.get("llm.cost")),
                    source_file=source_file,
                    source_line=source_line,
                    source_format="jaeger",
                    attributes=tags,
                )
            )
    return spans


def _parse_datadog_span(raw: dict[str, Any], source_file: str, source_line: int | None, idx: int) -> TraceSpan:
    # Support both Datadog LLM Observability JSON:API envelope and Datadog APM span dict
    sp = raw.get("attributes") if raw.get("type") == "span" and isinstance(raw.get("attributes"), dict) else raw
    meta = sp.get("meta") if isinstance(sp.get("meta"), dict) else {}
    metrics = sp.get("metrics") if isinstance(sp.get("metrics"), dict) else {}
    metadata = meta.get("metadata") if isinstance(meta.get("metadata"), dict) else {}

    trace_id = str(sp.get("trace_id") or meta.get("trace_id") or "dd-trace")
    span_id = str(sp.get("span_id") or raw.get("id") or f"dd-span-{idx}")
    parent_id = sp.get("parent_id")
    if parent_id in (None, "", 0, "0"):
        parent_id = None
    else:
        parent_id = str(parent_id)

    name = str(sp.get("name") or sp.get("resource") or f"dd-span-{idx}")
    start_ms = _parse_timestamp_ms(sp.get("start_ns") or sp.get("start") or sp.get("start_time"))
    dur_raw = _to_float(sp.get("duration"))
    dur_ms = (dur_raw / 1e6) if (dur_raw is not None and dur_raw > 1e5) else dur_raw
    end_ms = (start_ms + dur_ms) if (start_ms is not None and dur_ms is not None) else _parse_timestamp_ms(sp.get("end_time"))

    is_err = sp.get("error") in (1, True, "1", "true") or str(sp.get("status", "")).lower() == "error"
    status = "error" if is_err else "ok"
    err_obj = meta.get("error") if isinstance(meta.get("error"), dict) else {}
    error_msg = _stringify(
        err_obj.get("message") or meta.get("error.msg") or meta.get("error.message") or meta.get("error.type")
    ) if is_err else None

    model = (
        metadata.get("model_name")
        or meta.get("llm.model_name")
        or meta.get("ml_obs.meta.metadata.model_name")
        or meta.get("gen_ai.request.model")
        or meta.get("model")
    )
    provider = metadata.get("model_provider") or meta.get("ml_obs.meta.metadata.model_provider") or sp.get("service")
    tool_name = meta.get("tool.name") or meta.get("gen_ai.tool.name") or (name if str(sp.get("span_kind", "")).lower() == "tool" else None)

    span_kind = str(sp.get("span_kind") or meta.get("span.kind") or sp.get("type") or "").lower()
    if span_kind == "tool" or tool_name:
        kind = "tool"
    elif span_kind == "llm" or model:
        kind = "llm"
    elif span_kind in ("agent", "workflow"):
        kind = "agent"
    elif span_kind in ("retrieval", "retriever"):
        kind = "retriever"
    else:
        kind = "unknown"

    sys_prompt: str | None = None
    in_obj = meta.get("input")
    if isinstance(in_obj, dict) and isinstance(in_obj.get("messages"), list):
        sys_prompt, in_text = _extract_messages_text(in_obj["messages"])
    elif isinstance(in_obj, dict) and "value" in in_obj:
        in_text = _stringify(in_obj["value"])
    else:
        in_text = _stringify(in_obj or meta.get("input.value") or meta.get("gen_ai.prompt"))

    out_obj = meta.get("output")
    if isinstance(out_obj, dict) and isinstance(out_obj.get("messages"), list):
        _, out_text = _extract_messages_text(out_obj["messages"])
    elif isinstance(out_obj, dict) and "value" in out_obj:
        out_text = _stringify(out_obj["value"])
    else:
        out_text = _stringify(out_obj or meta.get("output.value") or meta.get("gen_ai.completion"))

    usage = TokenUsage(
        input_tokens=_to_int(metrics.get("input_tokens") or metrics.get("ml_obs.metrics.input_tokens") or metrics.get("prompt_tokens")),
        output_tokens=_to_int(metrics.get("output_tokens") or metrics.get("ml_obs.metrics.output_tokens") or metrics.get("completion_tokens")),
        cache_read_tokens=_to_int(metrics.get("cache_read_input_tokens") or metrics.get("cache_read_tokens")),
        cache_write_tokens=_to_int(metrics.get("cache_write_input_tokens") or metrics.get("cache_write_tokens")),
        total_tokens=_to_int(metrics.get("total_tokens") or metrics.get("ml_obs.metrics.total_tokens")),
    )

    attrs: dict[str, Any] = {}
    attrs.update(meta)
    if metadata:
        attrs.update(metadata)
    if sp.get("service"):
        attrs.setdefault("service.name", sp["service"])

    return TraceSpan(
        trace_id=trace_id,
        span_id=span_id,
        name=name,
        kind=kind,
        parent_id=parent_id,
        start_ms=start_ms,
        end_ms=end_ms,
        duration_ms=dur_ms,
        status=status,
        error_message=error_msg,
        model=str(model) if model else None,
        provider=str(provider) if provider else None,
        tool_name=str(tool_name) if tool_name else None,
        tool_arguments=_stringify(meta.get("tool.arguments") or meta.get("tool.parameters") or (in_text if kind == "tool" else None)),
        tool_output=_stringify(meta.get("tool.output") or (out_text if kind == "tool" else None)),
        system_prompt=sys_prompt or _stringify(meta.get("system_prompt")),
        input_text=in_text,
        output_text=out_text,
        usage=usage,
        reported_cost_usd=_to_float(metrics.get("estimated_total_cost") or metrics.get("total_cost")),
        source_file=source_file,
        source_line=source_line,
        source_format="datadog",
        attributes=attrs,
    )


def _parse_datadog_payload(obj: Any, source_file: str, source_line: int | None) -> list[TraceSpan]:
    raw_spans: list[dict[str, Any]] = []
    if isinstance(obj, dict):
        if isinstance(obj.get("data"), list):
            raw_spans = [s for s in obj["data"] if isinstance(s, dict)]
        elif isinstance(obj.get("traces"), list):
            for tr in obj["traces"]:
                if isinstance(tr, list):
                    raw_spans.extend(s for s in tr if isinstance(s, dict))
                elif isinstance(tr, dict):
                    raw_spans.append(tr)
        elif isinstance(obj.get("spans"), list):
            raw_spans = [s for s in obj["spans"] if isinstance(s, dict)]
        else:
            raw_spans = [obj]
    elif isinstance(obj, list):
        for item in obj:
            if isinstance(item, list):
                raw_spans.extend(s for s in item if isinstance(s, dict))
            elif isinstance(item, dict):
                raw_spans.append(item)
    return [_parse_datadog_span(s, source_file, source_line, i) for i, s in enumerate(raw_spans)]


def _parse_crewai_payload(obj: Any, source_file: str, source_line: int | None) -> list[TraceSpan]:
    items = obj if isinstance(obj, list) else [obj]
    spans: list[TraceSpan] = []

    def _emit_step(step: dict[str, Any], trace_id: str, parent_id: str | None, idx: int) -> None:
        agent_name = str(step.get("agent") or step.get("role") or step.get("agent_role") or "").strip() or None
        tool_name = step.get("tool") or step.get("tool_name")
        model = step.get("model") or step.get("llm")
        delegated_to = step.get("delegated_to") or step.get("coworker") or step.get("target_agent")

        if tool_name:
            kind = "tool"
        elif model or step.get("token_usage"):
            kind = "llm"
        else:
            kind = "agent"

        tu = step.get("token_usage") if isinstance(step.get("token_usage"), dict) else {}
        usage = TokenUsage(
            input_tokens=_to_int(tu.get("prompt_tokens") or tu.get("input_tokens") or step.get("prompt_tokens")),
            output_tokens=_to_int(tu.get("completion_tokens") or tu.get("output_tokens") or step.get("completion_tokens")),
            cache_read_tokens=_to_int(tu.get("cached_prompt_tokens") or tu.get("cache_read_tokens")),
            total_tokens=_to_int(tu.get("total_tokens")),
        )
        err = step.get("error")
        status = "error" if err else "ok"
        attrs: dict[str, Any] = {}
        if agent_name:
            attrs["crewai.agent"] = agent_name
            attrs["agent.name"] = agent_name
        if delegated_to:
            attrs["delegated_to"] = str(delegated_to)
        if step.get("task") or step.get("task_name"):
            attrs["crewai.task"] = _stringify(step.get("task") or step.get("task_name"))
        if isinstance(step.get("attributes"), dict):
            attrs.update(step["attributes"])

        spans.append(
            TraceSpan(
                trace_id=trace_id,
                span_id=str(step.get("span_id") or step.get("id") or f"crewai-{source_line or 0}-{idx}"),
                name=str(step.get("name") or tool_name or step.get("task_name") or agent_name or f"crewai-step-{idx}"),
                kind=kind,
                parent_id=str(step["parent_id"]) if step.get("parent_id") else parent_id,
                start_ms=_parse_timestamp_ms(step.get("start_time") or step.get("timestamp")),
                end_ms=_parse_timestamp_ms(step.get("end_time")),
                duration_ms=_to_float(step.get("duration_ms")),
                status=status,
                error_message=_stringify(err) if err else None,
                model=str(model) if model else None,
                provider="crewai",
                tool_name=str(tool_name) if tool_name else None,
                tool_arguments=_stringify(step.get("tool_input") or step.get("tool_arguments")),
                tool_output=_stringify(step.get("tool_output") or step.get("observation")),
                system_prompt=_stringify(step.get("system_prompt")),
                input_text=_stringify(step.get("input") or step.get("prompt") or step.get("task") or step.get("thought")),
                output_text=_stringify(step.get("output") or step.get("raw") or step.get("result") or step.get("observation")),
                usage=usage,
                reported_cost_usd=_to_float(step.get("cost") or step.get("total_cost")),
                source_file=source_file,
                source_line=source_line,
                source_format="crewai",
                attributes=attrs,
            )
        )

    for i, item in enumerate(items):
        if not isinstance(item, dict):
            continue
        trace_id = str(item.get("trace_id") or item.get("crew_id") or item.get("run_id") or "crewai-trace")
        nested = item.get("tasks_output") or item.get("tasks") or item.get("steps") or item.get("agent_steps")
        if isinstance(nested, list) and nested:
            root_id = str(item.get("id") or f"crewai-root-{i}")
            for j, st in enumerate(nested):
                if isinstance(st, dict):
                    _emit_step(st, trace_id, root_id, j)
                    sub_steps = st.get("steps") or st.get("tool_calls") or []
                    if isinstance(sub_steps, list):
                        for k, sub in enumerate(sub_steps):
                            if isinstance(sub, dict):
                                _emit_step(sub, trace_id, str(st.get("id") or f"crewai-{source_line or 0}-{j}"), j * 100 + k + 1)
        else:
            _emit_step(item, trace_id, None, i)
    return spans


def _parse_autogen_payload(obj: Any, source_file: str, source_line: int | None) -> list[TraceSpan]:
    items = obj if isinstance(obj, list) else [obj]
    spans: list[TraceSpan] = []

    def _emit_event(ev: dict[str, Any], trace_id: str, idx: int) -> None:
        sender = str(ev.get("sender") or ev.get("source_name") or ev.get("agent") or ev.get("name") or "").strip() or None
        recipient = str(ev.get("recipient") or ev.get("target_name") or ev.get("to") or "").strip() or None
        req = ev.get("request") if isinstance(ev.get("request"), dict) else {}
        resp = ev.get("response") if isinstance(ev.get("response"), dict) else {}

        model = ev.get("model") or resp.get("model") or req.get("model")
        usage_obj = ev.get("usage") or resp.get("usage") or {}
        if not isinstance(usage_obj, dict):
            usage_obj = {}
        usage = TokenUsage(
            input_tokens=_to_int(usage_obj.get("prompt_tokens") or usage_obj.get("input_tokens")),
            output_tokens=_to_int(usage_obj.get("completion_tokens") or usage_obj.get("output_tokens")),
            cache_read_tokens=_to_int(usage_obj.get("cached_tokens") or usage_obj.get("cache_read_tokens")),
            total_tokens=_to_int(usage_obj.get("total_tokens")),
        )

        # Tool call embedded in AutoGen event
        tc = ev.get("function_call") or ev.get("tool_call")
        tool_calls = ev.get("tool_calls")
        tool_name = ev.get("tool_name") or (tc.get("name") if isinstance(tc, dict) else None)
        tool_args = ev.get("tool_arguments") or (tc.get("arguments") if isinstance(tc, dict) else None)
        if not tool_name and isinstance(tool_calls, list) and tool_calls and isinstance(tool_calls[0], dict):
            fn = tool_calls[0].get("function") if isinstance(tool_calls[0].get("function"), dict) else tool_calls[0]
            tool_name = fn.get("name")
            tool_args = fn.get("arguments")

        if tool_name:
            kind = "tool"
        elif model or usage.input_tokens > 0:
            kind = "llm"
        else:
            kind = "agent"

        sys_prompt: str | None = None
        in_text: str | None = None
        if isinstance(req.get("messages"), list):
            sys_prompt, in_text = _extract_messages_text(req["messages"])
        else:
            in_text = _stringify(ev.get("content") or ev.get("message") or ev.get("input"))

        out_text = _stringify(ev.get("output") or resp.get("choices") or resp.get("content"))
        if not out_text and ev.get("role") == "tool":
            out_text = _stringify(ev.get("content"))

        err = ev.get("error")
        attrs: dict[str, Any] = {}
        if sender:
            attrs["autogen.agent"] = sender
            attrs["sender"] = sender
            attrs["agent.name"] = sender
        if recipient:
            attrs["recipient"] = recipient
            attrs["target_agent"] = recipient
        if isinstance(ev.get("attributes"), dict):
            attrs.update(ev["attributes"])

        spans.append(
            TraceSpan(
                trace_id=trace_id,
                span_id=str(ev.get("span_id") or ev.get("invocation_id") or ev.get("id") or f"autogen-{source_line or 0}-{idx}"),
                name=str(tool_name or (f"{sender}->{recipient}" if sender and recipient else sender) or f"autogen-{idx}"),
                kind=kind,
                parent_id=str(ev["parent_id"]) if ev.get("parent_id") else None,
                start_ms=_parse_timestamp_ms(ev.get("start_time") or ev.get("timestamp")),
                end_ms=_parse_timestamp_ms(ev.get("end_time")),
                duration_ms=_to_float(ev.get("duration_ms")),
                status="error" if err else "ok",
                error_message=_stringify(err) if err else None,
                model=str(model) if model else None,
                provider="autogen",
                tool_name=str(tool_name) if tool_name else None,
                tool_arguments=_stringify(tool_args),
                tool_output=_stringify(ev.get("tool_output") or (out_text if kind == "tool" else None)),
                system_prompt=sys_prompt,
                input_text=in_text,
                output_text=out_text,
                usage=usage,
                reported_cost_usd=_to_float(ev.get("cost")),
                source_file=source_file,
                source_line=source_line,
                source_format="autogen",
                attributes=attrs,
            )
        )

    for i, item in enumerate(items):
        if not isinstance(item, dict):
            continue
        trace_id = str(item.get("trace_id") or item.get("session_id") or item.get("conversation_id") or item.get("chat_id") or "autogen-trace")
        nested = item.get("chat_history") or item.get("messages") or item.get("events")
        if isinstance(nested, list) and nested:
            for j, ev in enumerate(nested):
                if isinstance(ev, dict):
                    _emit_event(ev, trace_id, j)
        else:
            _emit_event(item, trace_id, i)
    return spans


def _parse_records(records: list[tuple[Any, int | None]], source_file: str, input_format: str) -> tuple[str, list[TraceSpan]]:
    detected = input_format if input_format in SUPPORTED_FORMATS else ""
    if not detected:
        for obj, _ in records:
            fmt = _detect_record_format(obj)
            if fmt:
                detected = fmt
                break
    if not detected:
        raise ValueError(f"unable to detect trace format for {source_file}")

    spans: list[TraceSpan] = []
    for obj, lineno in records:
        if detected == "otlp":
            spans.extend(_parse_otlp_payload(obj, source_file, lineno))
        elif detected == "openinference":
            items = obj if isinstance(obj, list) else (obj.get("spans", [obj]) if isinstance(obj, dict) else [])
            for item in items:
                if isinstance(item, dict):
                    spans.append(_parse_openinference_span(item, source_file, lineno))
        elif detected == "langfuse":
            spans.extend(_parse_langfuse_payload(obj, source_file, lineno))
        elif detected == "langsmith":
            items = obj if isinstance(obj, list) else (obj.get("runs", [obj]) if isinstance(obj, dict) else [])
            for item in items:
                if isinstance(item, dict):
                    spans.append(_parse_langsmith_run(item, source_file, lineno))
        elif detected == "jaeger":
            spans.extend(_parse_jaeger_payload(obj, source_file, lineno))
        elif detected == "datadog":
            spans.extend(_parse_datadog_payload(obj, source_file, lineno))
        elif detected == "crewai":
            spans.extend(_parse_crewai_payload(obj, source_file, lineno))
        elif detected == "autogen":
            spans.extend(_parse_autogen_payload(obj, source_file, lineno))
    return detected, spans


def parse_text(text: str, source_file: str = "<input>", input_format: str = "auto") -> tuple[str, list[TraceSpan]]:
    """Parse JSON or JSONL/NDJSON trace text."""
    stripped = text.strip()
    if not stripped:
        raise ValueError(f"empty trace input: {source_file}")

    records: list[tuple[Any, int | None]] = []
    try:
        parsed = json.loads(stripped)
        records.append((parsed, 1))
    except json.JSONDecodeError:
        for lineno, raw_line in enumerate(text.splitlines(), start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                records.append((json.loads(line), lineno))
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON on line {lineno} of {source_file}: {exc}") from exc

    if not records:
        raise ValueError(f"no JSON records found in {source_file}")
    return _parse_records(records, source_file, input_format)


def parse_bytes(data: bytes, source_file: str = "<input>", input_format: str = "auto") -> tuple[str, list[TraceSpan]]:
    """Parse raw bytes as either OTLP Protobuf wire format or UTF-8 JSON/JSONL."""
    if not data:
        raise ValueError(f"empty trace input: {source_file}")
    if data[:2] == b"\x1f\x8b":
        data = gzip.decompress(data)

    want_pb = input_format == "otlp-protobuf"
    if want_pb:
        decoded = decode_otlp_protobuf(data)
        spans = _parse_otlp_payload(decoded, source_file, None)
        for sp in spans:
            sp.source_format = "otlp-protobuf"
        return "otlp-protobuf", spans

    # Auto-detect binary OTLP protobuf when input is not JSON/JSONL text
    stripped = data.lstrip()
    if input_format == "auto" and stripped and stripped[0:1] not in (b"{", b"["):
        try:
            decoded = decode_otlp_protobuf(data)
            spans = _parse_otlp_payload(decoded, source_file, None)
            if spans:
                for sp in spans:
                    sp.source_format = "otlp-protobuf"
                return "otlp-protobuf", spans
        except Exception:
            pass

    text = data.decode("utf-8")
    return parse_text(text, source_file=source_file, input_format=input_format)


def parse_file(path: Path, input_format: str = "auto") -> tuple[str, list[TraceSpan]]:
    """Parse a .json, .jsonl, .ndjson, .pb, .proto, .bin, .otlp, or .gz trace file."""
    raw = path.read_bytes()
    if input_format == "auto" and (
        path.suffix.lower() in (".pb", ".proto", ".bin", ".otlp")
        or path.name.lower().endswith((".pb.gz", ".proto.gz", ".bin.gz", ".otlp.gz"))
    ):
        return parse_bytes(raw, str(path), input_format="otlp-protobuf")
    return parse_bytes(raw, str(path), input_format=input_format)


def discover_trace_files(target: Path) -> list[Path]:
    """Return trace files for a file or directory target."""
    if target.is_file():
        return [target]
    if not target.is_dir():
        raise FileNotFoundError(f"path not found: {target}")
    files: list[Path] = []
    for p in sorted(target.rglob("*")):
        if not p.is_file():
            continue
        if any(part.startswith(".") for part in p.relative_to(target).parts):
            continue
        suf = p.suffix.lower()
        if suf in (".json", ".jsonl", ".ndjson", ".pb", ".proto", ".bin", ".otlp") or (
            suf == ".gz"
            and p.name.lower().endswith(
                (".json.gz", ".jsonl.gz", ".ndjson.gz", ".pb.gz", ".proto.gz", ".bin.gz", ".otlp.gz")
            )
        ):
            files.append(p)
    return files


def group_spans_into_traces(spans: list[TraceSpan]) -> list[Trace]:
    """Group flat spans into Trace objects sorted chronologically."""
    by_trace: dict[str, list[TraceSpan]] = {}
    for sp in spans:
        by_trace.setdefault(sp.trace_id, []).append(sp)

    traces: list[Trace] = []
    for tid, sp_list in by_trace.items():
        sp_list.sort(
            key=lambda s: (s.start_ms if s.start_ms is not None else float("inf"), s.source_line or 0, s.span_id)
        )
        src_files = sorted({s.source_file for s in sp_list})
        src_fmt = sp_list[0].source_format if sp_list else "unknown"
        traces.append(Trace(trace_id=tid, spans=sp_list, source_files=src_files, source_format=src_fmt))
    traces.sort(
        key=lambda t: (t.spans[0].start_ms if t.spans and t.spans[0].start_ms is not None else float("inf"), t.trace_id)
    )
    return traces
