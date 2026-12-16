#!/usr/bin/env bash
# Measure gateway latency across benchmark prompts and print timing JSON.
#
# Tunables (environment variables):
#   GATEWAY_URL        OpenAI-compatible gateway base URL (default: http://127.0.0.1:8080/v1)
#   GATEWAY_MODEL      registered gateway model id       (default: auto)
#   RUNS               number of built-in benchmark prompts to run (default: 4)
#   DRY_RUN=1          print the command instead of running it
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"

GATEWAY_URL="${GATEWAY_URL:-http://127.0.0.1:8080/v1}"
GATEWAY_MODEL="${GATEWAY_MODEL:-auto}"
RUNS="${RUNS:-4}"

run() {
  if [ "${DRY_RUN:-0}" = "1" ]; then
    printf '%s\n' "$*"
  else
    "$@"
  fi
}

run python3 "${HERE}/client.py" benchmark \
  --base-url "${GATEWAY_URL}" \
  --model "${GATEWAY_MODEL}" \
  --runs "${RUNS}"