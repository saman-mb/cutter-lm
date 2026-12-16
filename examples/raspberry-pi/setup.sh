#!/usr/bin/env bash
# Build the pinned llama.cpp release for Raspberry Pi (CPU only).
#
# Tunables (environment variables):
#   LLAMA_CPP_TAG      pinned llama.cpp release tag   (default: b4510,
#                      aligned with core/export/gguf.py's pinned checkout)
#   LLAMA_BUILD_DIR    checkout/build directory       (default: $HOME/llama.cpp)
#   LLAMA_CMAKE_FLAGS  extra cmake flags for the CPU build (see README.md)
#   LLAMA_JOBS         build parallelism              (default: online CPU count)
#   DRY_RUN=1          print commands instead of running them
set -euo pipefail

LLAMA_CPP_TAG="${LLAMA_CPP_TAG:-b4510}"
LLAMA_BUILD_DIR="${LLAMA_BUILD_DIR:-$HOME/llama.cpp}"
LLAMA_CMAKE_FLAGS="${LLAMA_CMAKE_FLAGS:--DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON}"
LLAMA_JOBS="${LLAMA_JOBS:-$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)}"

run() {
  if [ "${DRY_RUN:-0}" = "1" ]; then
    printf '%s\n' "$*"
  else
    "$@"
  fi
}

echo "[setup] building llama.cpp ${LLAMA_CPP_TAG} into ${LLAMA_BUILD_DIR}"

if [ ! -d "${LLAMA_BUILD_DIR}/.git" ]; then
  run git clone --depth 1 --branch "${LLAMA_CPP_TAG}" \
    https://github.com/ggml-org/llama.cpp "${LLAMA_BUILD_DIR}"
else
  echo "[setup] ${LLAMA_BUILD_DIR} already exists; reusing checkout"
fi

# Split user-supplied flags on whitespace; keep the array safe under `set -u`.
CMAKE_FLAGS=()
# shellcheck disable=SC2086
set -- ${LLAMA_CMAKE_FLAGS}
for flag in "$@"; do
  CMAKE_FLAGS+=("$flag")
done

run cmake -S "${LLAMA_BUILD_DIR}" -B "${LLAMA_BUILD_DIR}/build" ${CMAKE_FLAGS[@]+"${CMAKE_FLAGS[@]}"}
run cmake --build "${LLAMA_BUILD_DIR}/build" --config Release -j "${LLAMA_JOBS}"

echo "[setup] server binary: ${LLAMA_BUILD_DIR}/build/bin/llama-server"
echo "[setup] next: register the student GGUF with the gateway (see README.md),"
echo "[setup] then run ./infer.sh '<prompt>'"