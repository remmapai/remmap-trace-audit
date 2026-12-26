"""Unit tests for secret detection/scrubbing and all 6 report formatters."""

from __future__ import annotations

import csv
import io
import json

import pytest

from remmap_trace_audit.engine import audit_spans
from remmap_trace_audit.model import TokenUsage, TraceSpan
from remmap_trace_audit.report import render_report
from remmap_trace_audit.scrubber import find_secrets, scrub_text

SYNTHETIC_SECRETS = [
    ("OPENAI_KEY", "sk-proj-AbCdEfGhIjKlMnOpQrStUvWxYz123456"),
    ("ANTHROPIC_KEY", "sk-ant-api03-AbCdEfGhIjKlMnOpQrStUvWxYz123456"),
    ("XAI_KEY", "xai-AbCdEfGhIjKlMnOpQrStUvWxYz123456"),
    ("AWS_ACCESS_KEY", "AKIAIOSFODNN7EXAMPLE"),
    ("GITHUB_TOKEN", "ghp_1234567890abcdefghijklmnopqrstuvwx"),
    ("GOOGLE_API_KEY", "AIzaSyDaGmWKa4JsXZ-HjGw7ISLn_3namBGewQe"),
    ("SLACK_TOKEN", "xoxb-1234567890-abcdef123456"),
    ("STRIPE_KEY", "sk_live_1234567890abcdefghij"),
    ("JWT_TOKEN", "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U"),
    ("DATABASE_URI_CREDENTIAL", "postgresql://admin:SuperSecretPass99@db.example.com:5432/prod"),
    ("BEARER_TOKEN", "Bearer eySomeOpaqueSecretTokenValue1234567890"),
]


@pytest.mark.parametrize("expected_type,secret_val", SYNTHETIC_SECRETS)
def test_scrubber_detects_and_redacts_secret_types(expected_type: str, secret_val: str):
    text = f"Authorization context: {secret_val} end."
    matches = find_secrets(text, field_name="input_text")
    types = {m.secret_type for m in matches}
    assert expected_type in types
    scrubbed = scrub_text(text)
    assert secret_val not in scrubbed
    assert f"[REDACTED:{expected_type}]" in scrubbed
    for m in matches:
        assert secret_val not in m.redacted_preview


def test_pem_private_key_scrubbed():
    pem = "-----BEGIN RSA PRIVATE KEY-----\nMIIEpAIBAAKCAQEA1234567890abcdef\n-----END RSA PRIVATE KEY-----"
    matches = find_secrets(pem, "tool_output")
    assert any(m.secret_type == "PEM_PRIVATE_KEY" for m in matches)
    assert "MIIEpAIBAAKCAQEA" not in scrub_text(pem)


def test_secrets_never_leak_in_any_report_format():
    raw_secret = "sk-proj-NeverLeakThisSecretValue987654321"
    raw_db = "postgresql://svc:TopSecretDbPass42@db.internal:5432/app"
    spans = [
        TraceSpan(
            trace_id="t-sec",
            span_id="s-sec",
            name="chat",
            kind="llm",
            model="gpt-4.1",
            input_text=f"Use key {raw_secret} and db {raw_db} <script>alert(1)</script>",
            output_text="Done",
            usage=TokenUsage(input_tokens=500, output_tokens=100),
            start_ms=1000,
            end_ms=2000,
            source_file="leak.json",
            source_line=12,
        )
    ]
    report = audit_spans(spans, [{"path": "leak.json", "format": "otlp", "spans": 1, "findings": 0}])
    assert any(f.rule_id == "TRC015" for f in report.findings)
    # In-place span scrubbing also protects spans after audit
    assert raw_secret not in (spans[0].input_text or "")
    assert raw_db not in (spans[0].input_text or "")

    for fmt in ("text", "json", "markdown", "html", "csv", "sarif"):
        rendered = render_report(report, fmt)
        assert raw_secret not in rendered, f"raw secret leaked in {fmt}"
        assert raw_db not in rendered, f"raw DB credential leaked in {fmt}"
        assert "[REDACTED:" in rendered


def test_sarif_2_1_0_structure():
    spans = [
        TraceSpan(
            trace_id="t-sarif",
            span_id="s1",
            name="slow",
            kind="tool",
            tool_name="slow",
            start_ms=0,
            end_ms=45000,
            source_file="traces/run.jsonl",
            source_line=5,
        )
    ]
    report = audit_spans(spans, [{"path": "traces/run.jsonl", "format": "langsmith", "spans": 1, "findings": 0}])
    sarif = json.loads(render_report(report, "sarif"))
    assert sarif["version"] == "2.1.0"
    run = sarif["runs"][0]
    assert run["tool"]["driver"]["name"] == "remmap-trace-audit"
    assert len(run["tool"]["driver"]["rules"]) == 1
    assert run["tool"]["driver"]["rules"][0]["id"] == "TRC010"
    res = run["results"][0]
    assert res["ruleId"] == "TRC010"
    assert res["locations"][0]["physicalLocation"]["region"]["startLine"] == 5
    assert "fixes" in res


def test_html_report_standalone_no_cdn_no_scripts():
    spans = [
        TraceSpan(
            trace_id="t-html",
            span_id="s1",
            name="chat",
            kind="llm",
            model="gpt-4.1",
            input_text="hello",
            output_text="world",
            usage=TokenUsage(input_tokens=1000, output_tokens=200),
            start_ms=0,
            end_ms=500,
        )
    ]
    report = audit_spans(spans, [{"path": "a.json", "format": "otlp", "spans": 1, "findings": 0}])
    out = render_report(report, "html")
    assert "<!DOCTYPE html>" in out
    assert "<script" not in out.lower()
    assert "https://" not in out
    assert "http://" not in out
    assert "gpt-4.1" in out


def test_csv_report_parses_cleanly():
    spans = [
        TraceSpan(trace_id="t-csv", span_id="s1", name="bad", kind="agent", status="error", error_message="boom", start_ms=0, end_ms=100)
    ]
    report = audit_spans(spans, [{"path": "c.json", "format": "otlp", "spans": 1, "findings": 0}])
    rows = list(csv.DictReader(io.StringIO(render_report(report, "csv"))))
    assert len(rows) == 1
    assert rows[0]["rule_id"] == "TRC014"
    assert rows[0]["trace_id"] == "t-csv"
