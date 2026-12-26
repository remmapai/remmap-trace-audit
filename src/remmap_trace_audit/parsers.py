"""Auto-detecting offline parsers for OTLP GenAI, OpenInference, Langfuse, and LangSmith traces."""

from __future__ import annotations

import gzip
import json
from datetime import datetime
from pathlib import Path
from typing import Any

from .model import TokenUsage, Trace, TraceSpan

SUPPORTED_FORMATS = ("otlp", "openinference", "langfuse", "langsmith")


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
        if "traces" in obj or "observations" in obj:
            return "langfuse"
        if "data" in obj and isinstance(obj["data"], list) and obj["data"]:
            return _detect_record_format(obj["data"][0])
        if "run_type" in obj and ("trace_id" in obj or "id" in obj or "parent_run_id" in obj or "prompt_tokens" in obj):
            return "langsmith"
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


def parse_file(path: Path, input_format: str = "auto") -> tuple[str, list[TraceSpan]]:
    """Parse a .json, .jsonl, .ndjson, or .gz trace file."""
    if path.suffix.lower() == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            text = fh.read()
    else:
        text = path.read_text(encoding="utf-8")
    return parse_text(text, str(path), input_format=input_format)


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
        if suf in (".json", ".jsonl", ".ndjson") or (
            suf == ".gz" and p.name.lower().endswith((".json.gz", ".jsonl.gz", ".ndjson.gz"))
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
