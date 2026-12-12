![An etched cutter under sail on calm water, with the word cutter-lm in the sky, on parchment.](assets/hero.png)

[![ci](https://github.com/saman-mb/cutter-lm/actions/workflows/ci.yml/badge.svg)](https://github.com/saman-mb/cutter-lm/actions/workflows/ci.yml)
[![python](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![platform](https://img.shields.io/badge/platform-Apple%20Silicon-black.svg)](https://developer.apple.com/machine-learning/mlx/)
[![license](https://img.shields.io/badge/license-MIT%2FApache--2.0-blue.svg)](LICENSE-MIT)

> Frontier models do everything thinly. A cutter does a few jobs well.

**cutter-lm** fine-tunes small specialist models on Apple Silicon so they run on phones, Raspberry Pis, and other low-memory devices. You pick a narrow task set, generate contract-checked training data from a local teacher, LoRA-train a tiny base, fuse and quantize, then eval until the specialist is sharp enough to ship.

It is the training half of a local stack. Pair it with [neap](https://github.com/saman-mb/neap) when you want that specialist held to a hard action catalog inside a mobile or embedded app.

- Synthetic data from a local OpenAI-compatible teacher (LM Studio / `mlx_lm.server`).
- Leakage firewall so eval cases do not leak into train.
- BF16 LoRA, single-pass fuse + 4-bit/8-bit MLX export, run ledger and leaderboard.

## Quickstart

```bash
make setup
make test
```

### Run the example specialist pipeline (`Qwen3-0.6B` / `Qwen3-1.7B`)

`projects/example/` is a self-contained task-router project. Its prompts, schema, seeds, and held-out eval cases all live in this repository.

```bash
# 1. Start an OpenAI-compatible teacher (LM Studio or mlx_lm.server) on port 1235
make generate PROJECT=example N=4000

# 2. Validate against the project schema and invariants, drop held-out eval cases, and split
make filter PROJECT=example

# 3. BF16 LoRA train on Apple Silicon
make train PROJECT=example MODEL=qwen3-0.6b
make train PROJECT=example MODEL=qwen3-1.7b

# 4. Fuse the adapter and quantize to 4-bit MLX
make fuse PROJECT=example RUN=latest

# 5. Serve the fused model and run the in-repo eval command
make eval PROJECT=example RUN=latest
```

### Add a new fine-tuning project

```bash
make new-project NAME=my-agent
```

Edit `projects/my-agent/project.yaml`, `schema/`, `prompts/`, and `generators/scenarios.py`. `projects/example/` is a working reference: keep prompts, seeds, and eval fixtures inside the project directory. No changes to `core/` are required.

## Architecture

- **`core/`** — Shared, project-agnostic pipeline:
  - `teacher/` — Resumable batch synthetic data generation against a local OpenAI-compatible teacher.
  - `quality/` — JSON Schema validation, project invariant checks, exact + fuzzy n-gram eval-leakage firewall, and stratified `train.jsonl` / `valid.jsonl` splitting.
  - `train/` — BF16 LoRA runner wrapping `mlx_lm.lora` (`mask_prompt: true`, deterministic seeds, run manifests).
  - `export/` — Single-pass adapter fusion + 4-bit/8-bit MLX quantization (`mlx_lm.fuse`) + SHA-256 manifest + optional Hugging Face upload.
  - `eval/` — Ephemeral `mlx_lm.server` lifecycle + pluggable external eval runner so every target repo keeps its own authoritative eval suite.
  - `registry/` — Append-only `registry/runs.jsonl` and auto-generated `registry/LEADERBOARD.md`.
- **`configs/`** — Reusable hardware & LoRA presets (`0.6b`, `1.7b`, `3b/4b` BF16 LoRA).
- **`projects/`** — Isolated per-project workspaces (`_template/` for scaffolding; `example/` as a self-contained reference project).
- **`artifacts/`** — Gitignored local datasets, adapters, fused weights, and run logs.

## With neap

Train the specialist here. Run it under a catalog contract with [neap](https://github.com/saman-mb/neap) on the device. cutter-lm produces the weights; neap decides which actions the model may take.

## License

MIT OR Apache-2.0.
