# Raspberry Pi deployment example

Minimal, scriptable path to serving a distilled cutter student model on a
Raspberry Pi with [llama.cpp](https://github.com/ggml-org/llama.cpp) (CPU
only). All scripts support `DRY_RUN=1`, which prints the commands instead of
running them, so the flow can be reviewed on any machine.

> **Note:** these scripts are verified in dry-run mode and against a mocked
> gateway in `tests/test_pi_example.py`. Physical Raspberry Pi hardware is
> **not verified**.

## Files

| File | Purpose |
| --- | --- |
| `setup.sh` | Build the pinned llama.cpp release for the Pi CPU. |
| `infer.sh` | Send one prompt through the gateway, print measured timing JSON. |
| `benchmark.sh` | Measure gateway latency across benchmark prompts. |
| `client.py` | Python stdlib client (reuses `core.teacher.client.TeacherClient`); talks to the configured gateway only. |

## 1. Build llama.cpp (pinned, configurable CPU build)

The llama.cpp release tag is pinned for reproducibility:

```bash
LLAMA_CPP_TAG=b4725 ./setup.sh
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

## 2. Register the student GGUF with the gateway

The "gateway" is the OpenAI-compatible server (`llama-server`) running on the
Pi. Models become available to clients by registering a GGUF file with it:

1. Export/convert the fused student model to GGUF on the training machine
   (`make export` produces the fused MLX checkpoint; convert that to GGUF for
   llama.cpp).
2. Copy the GGUF onto the Pi and start the gateway with an explicit model id
   (the `--alias` is what clients select via `--model` / `GATEWAY_MODEL`):

   ```bash
   ~/llama.cpp/build/bin/llama-server \
     --model ~/models/cutter-student.gguf \
     --alias cutter-student-0.6b \
     --host 0.0.0.0 --port 8080
   ```

3. Verify the registration:

   ```bash
   curl -s http://127.0.0.1:8080/v1/models
   ```

   The response `data[].id` values are the registered model ids. With
   `GATEWAY_MODEL=auto` (the default) the client picks the first registered
   model automatically.

## 3. Infer and benchmark through the gateway

```bash
GATEWAY_URL=http://127.0.0.1:8080/v1 GATEWAY_MODEL=cutter-student-0.6b \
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
| `GATEWAY_URL` | `http://127.0.0.1:8080/v1` | `infer.sh`, `benchmark.sh`, `client.py` |
| `GATEWAY_MODEL` | `auto` (first registered model) | `infer.sh`, `benchmark.sh`, `client.py` |
| `RUNS` | `4` | `benchmark.sh` |
| `LLAMA_CPP_TAG` | `b4725` (pinned) | `setup.sh` |
| `LLAMA_CMAKE_FLAGS` | `-DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON` | `setup.sh` |
| `LLAMA_BUILD_DIR` | `$HOME/llama.cpp` | `setup.sh` |
| `LLAMA_JOBS` | online CPU count | `setup.sh` |
| `DRY_RUN` | `0` | all scripts |