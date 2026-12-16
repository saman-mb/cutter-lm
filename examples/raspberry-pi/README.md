# Raspberry Pi deployment example

Minimal, scriptable path to serving a distilled cutter student model on a
Raspberry Pi (CPU only). There are two server components, and they play
distinct roles:

- **`llama-server` (llama.cpp)** is the raw inference backend. It loads the
  student GGUF on the Pi's CPU and serves an OpenAI-compatible API on the
  backend port (default here: `8080`).
- **LiteLLM** is the gateway. It runs on port `4000`, registers the
  llama-server backend under a model alias, and is the **only** endpoint
  clients contact. No script or client in this example ever sends a request
  directly to the raw llama-server endpoint.

All scripts support `DRY_RUN=1`, which prints the commands instead of
running them, so the flow can be reviewed on any machine.

> **Note:** these scripts are verified in dry-run mode and against a mocked
> gateway in `tests/test_pi_example.py`. Physical Raspberry Pi hardware is
> **not verified**.

## Files

| File | Purpose |
| --- | --- |
| `setup.sh` | Build the pinned llama.cpp release for the Pi CPU. |
| `infer.sh` | Send one prompt through the LiteLLM gateway, print measured timing JSON. |
| `benchmark.sh` | Measure gateway latency across benchmark prompts. |
| `client.py` | Python stdlib client (reuses `core.teacher.client.TeacherClient`); talks to the LiteLLM gateway only. |

## 1. Build llama.cpp (pinned, configurable CPU build)

The llama.cpp release tag is pinned for reproducibility and aligned with the
pinned checkout used by `core/export/gguf.py` for GGUF export
(`llama_cpp_commit` documented in `docs/exports.md`):

```bash
LLAMA_CPP_TAG=b4510 ./setup.sh
```

CPU build flags are configurable via `LLAMA_CMAKE_FLAGS` (default
`-DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON`). For example, on a Pi 4/5 you
can disable native tuning or cap instructions:

```bash
LLAMA_CMAKE_FLAGS="-DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DGGML_OPENMP=OFF" \
LLAMA_JOBS=3 \
./setup.sh
```

Other knobs: `LLAMA_BUILD_DIR` (default `$HOME/llama.cpp`), `LLAMA_JOBS`
(default: online CPU count). Preview the exact commands without building:

```bash
DRY_RUN=1 ./setup.sh
```

Prerequisites on the Pi: `git`, `cmake`, `g++`, `python3` (stdlib only, no
pip installs needed for this example).

## 2. Start the backend and register it under LiteLLM

1. Export/convert the fused student model to GGUF on the training machine
   (`make export` produces the fused MLX checkpoint; convert that to GGUF for
   llama.cpp — see `core/export/gguf.py` and `docs/exports.md`).
2. Copy the GGUF onto the Pi and start `llama-server` as the backend. This is
   the raw inference engine; keep it bound to localhost since clients never
   talk to it directly:

   ```bash
   ~/llama.cpp/build/bin/llama-server \
     --model ~/models/cutter-student.gguf \
     --alias cutter-student-0.6b \
     --host 127.0.0.1 --port 8080
   ```

3. Register that backend under LiteLLM with the model alias clients will
   select. In your LiteLLM config (`config.yaml`):

   ```yaml
   model_list:
     - model_name: cutter-student-0.6b   # alias clients pass via --model / GATEWAY_MODEL
       litellm_params:
         model: openai/cutter-student-0.6b
         api_base: http://127.0.0.1:8080/v1   # the llama-server backend
         api_key: dummy
   ```

   Then start LiteLLM on port 4000:

   ```bash
   litellm --config config.yaml --host 0.0.0.0 --port 4000
   ```

4. Verify the registration **through the gateway**:

   ```bash
   curl -s http://localhost:4000/v1/models
   ```

   The response `data[].id` values are the model ids registered under
   LiteLLM. With `GATEWAY_MODEL=auto` (the default) the client picks the
   first registered model automatically.

## 3. Infer and benchmark through the LiteLLM gateway

All client calls go to port 4000 only:

```bash
GATEWAY_URL=http://localhost:4000/v1 GATEWAY_MODEL=cutter-student-0.6b \
  ./infer.sh 'add 2 + 2'
```

`client.py` always sends the project's student system prompt
(`projects/example/prompts/student_system.txt`) as the system message, then
your prompt as the user message. Output is measured-timing JSON:

```json
{
  "model": "cutter-student-0.6b",
  "prompt": "add 2 + 2",
  "response": "{...}",
  "latency_s": 0.8123
}
```

Benchmark runs the built-in prompt set (or your own via `--prompt-file`
through `client.py benchmark`) and reports min/mean/max latency:

```bash
RUNS=4 ./benchmark.sh
DRY_RUN=1 ./benchmark.sh   # print the command instead of running it
```

## Configuration summary

| Variable | Default | Used by |
| --- | --- | --- |
| `GATEWAY_URL` | `http://localhost:4000/v1` (LiteLLM gateway) | `infer.sh`, `benchmark.sh`, `client.py` |
| `GATEWAY_MODEL` | `auto` (first registered model) | `infer.sh`, `benchmark.sh`, `client.py` |
| `RUNS` | `4` | `benchmark.sh` |
| `LLAMA_CPP_TAG` | `b4510` (pinned, aligned with `core/export/gguf.py`) | `setup.sh` |
| `LLAMA_CMAKE_FLAGS` | `-DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON` | `setup.sh` |
| `LLAMA_BUILD_DIR` | `$HOME/llama.cpp` | `setup.sh` |
| `LLAMA_JOBS` | online CPU count | `setup.sh` |
| `DRY_RUN` | `0` | all scripts |