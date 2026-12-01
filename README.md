# mlx-forge

General-purpose Apple Silicon (`mlx-lm`) model fine-tuning monorepo built for local BF16 LoRA training, adapter fusion, single-pass 4-bit quantization, and automated eval tracking.

## Architecture

- **`core/`** — Shared, project-agnostic pipeline:
  - `teacher/` — Resumable batch synthetic data generation against a local OpenAI-compatible teacher (LM Studio / `mlx_lm.server`).
  - `quality/` — JSON Schema validation, project invariant checks, **exact + fuzzy n-gram eval-leakage firewall**, and stratified `train.jsonl` / `valid.jsonl` splitting.
  - `train/` — BF16 LoRA runner wrapping `mlx_lm.lora` (`mask_prompt: true`, deterministic seeds, run manifests).
  - `export/` — Single-pass adapter fusion + 4-bit/8-bit MLX quantization (`mlx_lm.fuse`) + SHA-256 manifest + optional Hugging Face upload.
  - `eval/` — Ephemeral `mlx_lm.server` lifecycle + pluggable external eval runner so every target repo keeps its own authoritative eval suite.
  - `registry/` — Append-only `registry/runs.jsonl` and auto-generated `registry/LEADERBOARD.md`.
- **`configs/`** — Reusable hardware & LoRA presets (`0.6b`, `1.7b`, `3b/4b` BF16 LoRA).
- **`projects/`** — Isolated per-project workspaces (`_template/` for scaffolding new projects; `nori/` as the first reference tenant).
- **`artifacts/`** — Gitignored local generated datasets, adapters, fused weights, and run logs.

## Quickstart

```bash
make setup
make test
```

### Run the Nori Specialist Pipeline (`Qwen3-0.6B` / `Qwen3-1.7B`)

```bash
# 1. Start LM Studio with a strong local teacher (e.g. 27B–40B) on port 1235 (or 1234)
make generate PROJECT=nori N=4000

# 2. Validate against Nori's contract + firewall against all 119 eval cases + split
make filter PROJECT=nori

# 3. BF16 LoRA train (fast on M5 Ultra: ~2m for 0.6B, ~5m for 1.7B)
make train PROJECT=nori MODEL=qwen3-0.6b
make train PROJECT=nori MODEL=qwen3-1.7b

# 4. Fuse adapter & quantize to 4-bit MLX (ready for iOS MLXInferenceRuntime)
make fuse PROJECT=nori RUN=latest

# 5. Serve fused 4-bit model & run Nori's 9-suite eval harness
make eval PROJECT=nori RUN=latest
```

### Add a New Fine-Tuning Project

```bash
make new-project NAME=my-agent
```

Edit `projects/my-agent/project.yaml`, `schema/`, and `generators/scenarios.py` — no changes to `core/` required.
