![An etched cutter under sail on calm water, with the word cutter-lm in the sky, on parchment.](assets/hero.png)

[![ci](https://github.com/saman-mb/cutter-lm/actions/workflows/ci.yml/badge.svg)](https://github.com/saman-mb/cutter-lm/actions/workflows/ci.yml)
[![python](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![platform](https://img.shields.io/badge/platform-Apple%20Silicon-black.svg)](https://developer.apple.com/machine-learning/mlx/)
[![license](https://img.shields.io/badge/license-MIT%2FApache--2.0-blue.svg)](LICENSE-MIT)

> Frontier models do everything thinly. A cutter does a few jobs well.

**cutter-lm** trains specialist language models on your own data. Start with a task router on Apple Silicon, or use the optional [Transformers + PEFT backend](docs/distributed.md) for other hardware and distributed training. The seven recipes are examples, not benchmark claims.

## Quickstart

From a source checkout with [uv](https://docs.astral.sh/uv/):

```bash
uv sync --locked --extra dev
uv run cutter doctor
uv run cutter recipes list
uv run cutter demo                       # labelled fixture, no inference
uv run cutter quickstart --dry-run
uv run cutter quickstart                 # MLX: train and export
uv run cutter dashboard --project example-quickstart --live
```

Open http://127.0.0.1:8095. Quickstart uses 256 bundled examples and a short Qwen3-0.6B LoRA preset. Allow roughly 1.5 GB for the initial checkpoint plus space for snapshots and exports. Set `HF_HUB_OFFLINE=1` if cached. No teacher or model upload is required. The dashboard includes local prompts and paths: keep it private.

**Inference is separate.** Register the exported model with your OpenAI-compatible gateway, set `OPENAI_API_KEY` if required, then run `uv run cutter quickstart --resume --gateway-model YOUR_ALIAS` for the smoke evaluation. The default gateway is `http://localhost:4000/v1`. A successful export alone does not verify inference.

## From data to evaluation

```bash
uv run cutter import data.csv --project example --preview
uv run cutter filter --project example
uv run cutter train --project example --model qwen3-0.6b
uv run cutter export --project example --formats mlx4 mlx8
uv run cutter eval --project example --gateway-model YOUR_ALIAS
uv run cutter compare base/results.json tuned/results.json
uv run cutter report tuned/results.json --output share --baseline base/results.json
```

Remove `--preview` to import. For synthetic training, configure the teacher gateway alias in the project and inspect `uv run cutter run example --dry-run`. Use `cutter improve validation.json` to **plan** a bounded data top-up, never using final benchmark feedback. [Flagship protocol](docs/flagship.md) · [Exports](docs/exports.md) · [Private-by-default publishing](docs/publishing.md) · [iOS](examples/ios/README.md) · [Raspberry Pi](examples/raspberry-pi/README.md) · [neap adapter](examples/neap).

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
  - `eval/` — Gateway-backed scoring + pluggable external eval runner so every target repo keeps its own authoritative eval suite.
  - `registry/` — Append-only `registry/runs.jsonl` and auto-generated `registry/LEADERBOARD.md`.
- **`configs/`** — Reusable hardware & LoRA presets (`0.6b`, `1.7b`, `3b/4b` BF16 LoRA).
- **`projects/`** — Isolated per-project workspaces (`_template/` for scaffolding; `example/` as a self-contained reference project).
- **`artifacts/`** — Gitignored local datasets, adapters, fused weights, and run logs.

## With neap

Train the specialist here. Run it under a catalog contract with [neap](https://github.com/saman-mb/neap) on the device. cutter-lm produces the weights; neap decides which actions the model may take.

## License

MIT OR Apache-2.0.
