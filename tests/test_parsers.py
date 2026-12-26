"""Unit tests for OTLP GenAI, OpenInference, Langfuse, and LangSmith trace parsers."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest

from remmap_trace_audit.parsers import (
    discover_trace_files,
    group_spans_into_traces,
    parse_file,
    parse_text,
)


def test_parse_otlp_genai_json():
    payload = {
        "resourceSpans": [
            {
                "resource": {"attributes": [{"key": "service.name", "value": {"stringValue": "agent-svc"}}]},
                "scopeSpans": [
                    {
                        "spans": [
                            {
                                "traceId": "t-otlp-1",
                                "spanId": "s-1",
                                "name": "chat gpt-4.1",
                                "startTimeUnixNano": "1735000000000000000",
                                "endTimeUnixNano": "1735000001500000000",
                                "status": {"code": "STATUS_CODE_OK"},
                                "attributes": [
                                    {"key": "gen_ai.operation.name", "value": {"stringValue": "chat"}},
                                    {"key": "gen_ai.request.model", "value": {"stringValue": "gpt-4.1"}},
                                    {"key": "gen_ai.usage.input_tokens", "value": {"intValue": "2000"}},
                                    {"key": "gen_ai.usage.output_tokens", "value": {"intValue": "400"}},
                                    {"key": "gen_ai.usage.cache_read.input_tokens", "value": {"intValue": "1200"}},
                                    {"key": "gen_ai.usage.cache_creation.input_tokens", "value": {"intValue": "100"}},
                                ],
                                "events": [
                                    {"name": "gen_ai.system.message", "attributes": [{"key": "content", "value": {"stringValue": "Be helpful"}}]},
                                    {"name": "gen_ai.user.message", "attributes": [{"key": "content", "value": {"stringValue": "Hello"}}]},
                                    {"name": "gen_ai.assistant.message", "attributes": [{"key": "content", "value": {"stringValue": "Hi there"}}]},
                                ],
                            },
                            {
                                "traceId": "t-otlp-1",
                                "spanId": "s-2",
                                "parentSpanId": "s-1",
                                "name": "execute_tool",
                                "startTimeUnixNano": "1735000001600000000",
                                "endTimeUnixNano": "1735000001900000000",
                                "attributes": [
                                    {"key": "gen_ai.operation.name", "value": {"stringValue": "execute_tool"}},
                                    {"key": "gen_ai.tool.name", "value": {"stringValue": "search_docs"}},
                                    {"key": "gen_ai.tool.call.arguments", "value": {"stringValue": "{\"q\":\"sarif\"}"}},
                                    {"key": "gen_ai.tool.call.result", "value": {"stringValue": "found 3 docs"}},
                                ],
                            },
                        ]
                    }
                ],
            }
        ]
    }
    fmt, spans = parse_text(json.dumps(payload))
    assert fmt == "otlp"
    assert len(spans) == 2
    llm, tool = spans[0], spans[1]
    assert llm.kind == "llm"
    assert llm.model == "gpt-4.1"
    assert llm.usage.input_tokens == 2000
    assert llm.usage.output_tokens == 400
    assert llm.usage.cache_read_tokens == 1200
    assert llm.usage.cache_write_tokens == 100
    assert llm.system_prompt == "Be helpful"
    assert pytest.approx(llm.effective_duration_ms(), abs=1.0) == 1500.0
    assert tool.kind == "tool"
    assert tool.tool_name == "search_docs"
    assert tool.tool_output == "found 3 docs"


def test_parse_otlp_error_and_exception_event():
    payload = {
        "resourceSpans": [
            {
                "scopeSpans": [
                    {
                        "spans": [
                            {
                                "traceId": "t-err",
                                "spanId": "s-err",
                                "name": "tool_call",
                                "startTimeUnixNano": 1735000000000000000,
                                "endTimeUnixNano": 1735000000500000000,
                                "status": {"code": 2, "message": "upstream timeout"},
                                "attributes": [{"key": "gen_ai.tool.name", "value": {"stringValue": "http_get"}}],
                            }
                        ]
                    }
                ]
            }
        ]
    }
    fmt, spans = parse_text(json.dumps(payload))
    assert fmt == "otlp"
    assert spans[0].status == "error"
    assert "timeout" in (spans[0].error_message or "")


def test_parse_openinference_jsonl():
    lines = [
        json.dumps(
            {
                "name": "llm_step",
                "context": {"trace_id": "oi-t1", "span_id": "oi-s1"},
                "start_time": "2026-12-20T10:00:00Z",
                "end_time": "2026-12-20T10:00:02.500Z",
                "status_code": "OK",
                "attributes": {
                    "openinference.span.kind": "LLM",
                    "llm.model_name": "claude-sonnet-4",
                    "llm.token_count.prompt": 1500,
                    "llm.token_count.completion": 300,
                    "llm.token_count.prompt_details.cache_read": 1000,
                    "llm.input_messages.0.message.role": "system",
                    "llm.input_messages.0.message.content": "System instructions.",
                    "llm.input_messages.1.message.role": "user",
                    "llm.input_messages.1.message.content": "Analyze logs.",
                    "llm.output_messages.0.message.content": "Logs look clean.",
                },
            }
        ),
        json.dumps(
            {
                "name": "db_query",
                "context": {"trace_id": "oi-t1", "span_id": "oi-s2"},
                "parent_id": "oi-s1",
                "start_time": "2026-12-20T10:00:02.500Z",
                "end_time": "2026-12-20T10:00:03.000Z",
                "status_code": "ERROR",
                "status_message": "connection refused",
                "attributes": {
                    "openinference.span.kind": "TOOL",
                    "tool.name": "db_query",
                    "tool.parameters": "{\"sql\":\"SELECT 1\"}",
                    "output.value": "error",
                },
            }
        ),
    ]
    fmt, spans = parse_text("\n".join(lines))
    assert fmt == "openinference"
    assert len(spans) == 2
    assert spans[0].model == "claude-sonnet-4"
    assert spans[0].usage.cache_read_tokens == 1000
    assert spans[0].system_prompt == "System instructions."
    assert pytest.approx(spans[0].effective_duration_ms(), abs=1.0) == 2500.0
    assert spans[1].kind == "tool"
    assert spans[1].status == "error"
    assert spans[1].error_message == "connection refused"


def test_parse_langfuse_nested_and_flat():
    payload = {
        "traces": [
            {
                "id": "lf-t1",
                "observations": [
                    {
                        "id": "lf-o1",
                        "traceId": "lf-t1",
                        "type": "GENERATION",
                        "name": "gen-1",
                        "model": "gemini-2.5-flash",
                        "level": "DEFAULT",
                        "startTime": "2026-12-20T11:00:00Z",
                        "endTime": "2026-12-20T11:00:01Z",
                        "usageDetails": {"input": 900, "output": 150, "cache_read_input_tokens": 500},
                        "input": [{"role": "system", "content": "Be brief"}, {"role": "user", "content": "Hi"}],
                        "output": "Hello!",
                    }
                ],
            }
        ],
        "observations": [
            {
                "id": "lf-o2",
                "traceId": "lf-t1",
                "parentObservationId": "lf-o1",
                "type": "SPAN",
                "name": "tool_fetch",
                "level": "ERROR",
                "statusMessage": "404 Not Found",
                "startTime": "2026-12-20T11:00:01Z",
                "endTime": "2026-12-20T11:00:01.300Z",
                "input": {"url": "https://example.invalid"},
                "output": "not found",
            }
        ],
    }
    fmt, spans = parse_text(json.dumps(payload))
    assert fmt == "langfuse"
    assert len(spans) == 2
    assert spans[0].kind == "llm"
    assert spans[0].usage.cache_read_tokens == 500
    assert spans[0].system_prompt == "Be brief"
    assert spans[1].kind == "tool"
    assert spans[1].status == "error"


def test_parse_langsmith_jsonl():
    lines = [
        json.dumps(
            {
                "id": "ls-1",
                "trace_id": "ls-trace",
                "name": "agent_exec",
                "run_type": "agent",
                "start_time": "2026-12-20T12:00:00Z",
                "end_time": "2026-12-20T12:00:04Z",
                "inputs": {"q": "status"},
                "outputs": {"a": "ok"},
            }
        ),
        json.dumps(
            {
                "id": "ls-2",
                "trace_id": "ls-trace",
                "parent_run_id": "ls-1",
                "name": "ChatAnthropic",
                "run_type": "llm",
                "start_time": "2026-12-20T12:00:00.500Z",
                "end_time": "2026-12-20T12:00:02.000Z",
                "prompt_tokens": 3000,
                "completion_tokens": 500,
                "prompt_token_details": {"cache_read": 2000, "cache_creation": 200},
                "extra": {"metadata": {"ls_model_name": "claude-3-7-sonnet", "ls_provider": "anthropic"}},
                "inputs": {"messages": [[{"role": "system", "content": "Sys"}, {"role": "user", "content": "Q"}]]},
                "outputs": {"text": "Answer"},
                "error": None,
            }
        ),
    ]
    fmt, spans = parse_text("\n".join(lines))
    assert fmt == "langsmith"
    assert len(spans) == 2
    assert spans[1].model == "claude-3-7-sonnet"
    assert spans[1].usage.input_tokens == 3000
    assert spans[1].usage.cache_read_tokens == 2000
    assert spans[1].usage.cache_write_tokens == 200
    assert spans[1].system_prompt == "Sys"


def test_parse_gzip_file_and_directory_discovery(tmp_path: Path):
    gz_file = tmp_path / "trace.jsonl.gz"
    rec = {
        "id": "r1",
        "trace_id": "t-gz",
        "name": "ChatOpenAI",
        "run_type": "llm",
        "prompt_tokens": 100,
        "completion_tokens": 50,
        "extra": {"metadata": {"ls_model_name": "gpt-4o-mini"}},
    }
    with gzip.open(gz_file, "wt", encoding="utf-8") as fh:
        fh.write(json.dumps(rec) + "\n")

    (tmp_path / ".hidden.json").write_text("{}", encoding="utf-8")
    (tmp_path / "notes.txt").write_text("ignore me", encoding="utf-8")

    found = discover_trace_files(tmp_path)
    assert found == [gz_file]
    fmt, spans = parse_file(gz_file)
    assert fmt == "langsmith"
    assert len(spans) == 1
    assert spans[0].trace_id == "t-gz"


def test_parse_errors_on_empty_or_invalid():
    with pytest.raises(ValueError, match="empty"):
        parse_text("   ")
    with pytest.raises(ValueError, match="invalid JSON"):
        parse_text("{not valid json")
    with pytest.raises(ValueError, match="unable to detect"):
        parse_text('{"foo": "bar"}')


def test_group_spans_chronological():
    _, spans = parse_text(
        "\n".join(
            [
                json.dumps({"id": "b", "trace_id": "t1", "name": "second", "run_type": "tool", "start_time": "2026-12-20T12:00:05Z", "end_time": "2026-12-20T12:00:06Z"}),
                json.dumps({"id": "a", "trace_id": "t1", "name": "first", "run_type": "tool", "start_time": "2026-12-20T12:00:01Z", "end_time": "2026-12-20T12:00:02Z"}),
            ]
        )
    )
    traces = group_spans_into_traces(spans)
    assert len(traces) == 1
    assert [s.span_id for s in traces[0].spans] == ["a", "b"]
    assert pytest.approx(traces[0].duration_ms, abs=1.0) == 5000.0
