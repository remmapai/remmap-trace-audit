"""Unit tests for CLI commands, baselines, ignore files, and MCP stdio server."""

from __future__ import annotations

import json
from pathlib import Path

from remmap_trace_audit.cli import main as cli_main
from remmap_trace_audit.mcp_server import handle_rpc_message

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"


def test_cli_list_rules_and_pricing(capsys):
    rc = cli_main(["list-rules", "--format", "json"])
    assert rc == 0
    rules = json.loads(capsys.readouterr().out)
    assert len(rules) == 25

    rc2 = cli_main(["list-pricing", "--format", "json"])
    assert rc2 == 0
    pricing = json.loads(capsys.readouterr().out)
    assert "gpt-4.1" in pricing["models"]
    assert "claude-sonnet-4" in pricing["models"]


def test_cli_audit_examples_all_formats(tmp_path: Path, capsys):
    for fmt in ("text", "json", "markdown", "html", "csv", "sarif"):
        out_file = tmp_path / f"report.{fmt}"
        rc = cli_main(["audit", str(EXAMPLES_DIR), "--format", fmt, "--output", str(out_file), "--fail-on", "error"])
        assert rc == 0
        assert out_file.is_file()
        assert out_file.stat().st_size > 20


def test_cli_fail_on_and_baseline_workflow(tmp_path: Path, capsys):
    trace_file = tmp_path / "failing.jsonl"
    trace_file.write_text(
        json.dumps(
            {
                "id": "r1",
                "trace_id": "t-fail",
                "name": "agent",
                "run_type": "agent",
                "start_time": "2026-12-20T12:00:00Z",
                "end_time": "2026-12-20T12:00:01Z",
                "error": "fatal crash",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    baseline_file = tmp_path / "baseline.json"

    # First run fails on error and writes baseline
    rc1 = cli_main(["audit", str(trace_file), "--write-baseline", str(baseline_file), "--fail-on", "error"])
    assert rc1 == 1
    assert baseline_file.is_file()
    capsys.readouterr()

    # Second run with baseline suppresses known finding and passes
    rc2 = cli_main(["audit", str(trace_file), "--baseline", str(baseline_file), "--format", "json", "--fail-on", "error"])
    assert rc2 == 0
    data = json.loads(capsys.readouterr().out)
    assert data["summary"]["findings"]["total"] == 0
    assert data["summary"]["baseline_suppressed"] == 1


def test_cli_ignore_file_text_and_json(tmp_path: Path, capsys):
    trace_file = tmp_path / "err.jsonl"
    trace_file.write_text(
        json.dumps(
            {
                "id": "r1",
                "trace_id": "t-ig",
                "name": "agent",
                "run_type": "agent",
                "start_time": "2026-12-20T12:00:00Z",
                "end_time": "2026-12-20T12:00:01Z",
                "error": "boom",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    ig_txt = tmp_path / "ignore.txt"
    ig_txt.write_text("# suppress TRC014\nTRC014:err.jsonl\n", encoding="utf-8")
    rc = cli_main(["audit", str(trace_file), "--ignore-file", str(ig_txt), "--fail-on", "error"])
    assert rc == 0
    capsys.readouterr()

    ig_json = tmp_path / "ignore.json"
    ig_json.write_text(json.dumps({"ignore": ["TRC014"]}), encoding="utf-8")
    rc2 = cli_main(["audit", str(trace_file), "--ignore-file", str(ig_json), "--fail-on", "error"])
    assert rc2 == 0


def test_mcp_server_protocol_and_tools():
    init = handle_rpc_message({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init is not None
    assert init["result"]["serverInfo"]["name"] == "remmap-trace-audit"

    assert handle_rpc_message({"jsonrpc": "2.0", "id": 2, "method": "ping"})["result"] == {}
    assert handle_rpc_message({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None

    tools_resp = handle_rpc_message({"jsonrpc": "2.0", "id": 3, "method": "tools/list"})
    tool_names = {t["name"] for t in tools_resp["result"]["tools"]}
    assert tool_names == {"audit_trace_text", "audit_trace_file", "list_rules", "list_pricing"}

    # list_rules
    lr = handle_rpc_message({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "list_rules", "arguments": {}}})
    lr_data = json.loads(lr["result"]["content"][0]["text"])
    assert len(lr_data["rules"]) == 25

    # list_pricing
    lp = handle_rpc_message({"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "list_pricing", "arguments": {}}})
    lp_data = json.loads(lp["result"]["content"][0]["text"])
    assert "gpt-4.1" in lp_data["models"]

    # audit_trace_file
    af = handle_rpc_message(
        {
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {"name": "audit_trace_file", "arguments": {"path": str(EXAMPLES_DIR / "otlp_genai_trace.json")}},
        }
    )
    af_data = json.loads(af["result"]["content"][0]["text"])
    assert af_data["summary"]["traces"] == 1
    assert af_data["summary"]["total_cost_usd"] > 0

    # audit_trace_text
    sample = (EXAMPLES_DIR / "langfuse_export.json").read_text(encoding="utf-8")
    at = handle_rpc_message(
        {
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/call",
            "params": {"name": "audit_trace_text", "arguments": {"trace_text": sample}},
        }
    )
    at_data = json.loads(at["result"]["content"][0]["text"])
    assert at_data["summary"]["traces"] == 1

    # unknown tool returns isError
    err = handle_rpc_message({"jsonrpc": "2.0", "id": 8, "method": "tools/call", "params": {"name": "nope", "arguments": {}}})
    assert err["result"]["isError"] is True

    # unknown method returns JSON-RPC error
    unk = handle_rpc_message({"jsonrpc": "2.0", "id": 9, "method": "bogus/method"})
    assert unk["error"]["code"] == -32601
