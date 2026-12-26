#!/usr/bin/env bash
set -euo pipefail
ACTION_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${ACTION_DIR}/src:${PYTHONPATH:-}"
TARGET="${INPUT_PATH:?path input is required}"
FORMAT="${INPUT_FORMAT:-auto}"
FAIL_ON="${INPUT_FAIL_ON:-error}"
if [[ "${FAIL_ON}" == "never" ]]; then
  FAIL_ON="none"
fi

ARGS=(audit "${TARGET}" --input-format "${FORMAT}" --fail-on "${FAIL_ON}")
if [[ -n "${INPUT_PRICING_FILE:-}" ]]; then
  ARGS+=(--pricing "${INPUT_PRICING_FILE}")
fi
if [[ -n "${INPUT_MAX_TRACE_COST:-}" ]]; then
  ARGS+=(--max-trace-cost "${INPUT_MAX_TRACE_COST}")
fi
if [[ -n "${INPUT_MAX_TOTAL_COST:-}" ]]; then
  ARGS+=(--max-total-cost "${INPUT_MAX_TOTAL_COST}")
fi
if [[ -n "${INPUT_ALLOWED_DOMAINS:-}" ]]; then
  ARGS+=(--allowed-domains "${INPUT_ALLOWED_DOMAINS}")
fi
if [[ -n "${INPUT_BASELINE:-}" ]]; then
  ARGS+=(--baseline "${INPUT_BASELINE}")
fi

if [[ -n "${INPUT_SARIF_FILE:-}" ]]; then
  python3 -m remmap_trace_audit "${ARGS[@]}" --format sarif --output "${INPUT_SARIF_FILE}" --fail-on none
fi
if [[ -n "${INPUT_HTML_FILE:-}" ]]; then
  python3 -m remmap_trace_audit "${ARGS[@]}" --format html --output "${INPUT_HTML_FILE}" --fail-on none
fi

python3 -m remmap_trace_audit "${ARGS[@]}"
