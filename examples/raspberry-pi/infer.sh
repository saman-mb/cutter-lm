#!/usr/bin/env bash
# Send one prompt through the configured gateway and print measured timing JSON.
#
# Tunables (environment variables):
#   GATEWAY_URL        LiteLLM gateway base URL          (default: http://localhost:4000/v1)
#   GATEWAY_MODEL      model id registered under LiteLLM (default: auto)
#   DRY_RUN=1          print the command instead of running it
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"

if [ "$#" -lt 1 ]; then
  echo "usage: infer.sh '<prompt>'" >&2
  exit 2
fi
PROMPT="$1"

GATEWAY_URL="${GATEWAY_URL:-http://localhost:4000/v1}"
GATEWAY_MODEL="${GATEWAY_MODEL:-auto}"

run() {
  if [ "${DRY_RUN:-0}" = "1" ]; then
    printf '%s\n' "$*"
  else
    "$@"
  fi
}

run python3 "${HERE}/client.py" infer \
  --base-url "${GATEWAY_URL}" \
  --model "${GATEWAY_MODEL}" \
  --prompt "${PROMPT}"