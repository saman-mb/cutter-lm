.PHONY: help setup test lint new-project generate filter train fuse eval publish leaderboard dashboard

PROJECT ?= example
MODEL ?= qwen3-0.6b
N ?= 4000
SEED ?= 42
CATEGORIES ?=
RUN ?= latest
PRESET ?=

help:
	@echo "cutter-lm — Apple Silicon MLX Fine-Tuning Monorepo"
	@echo ""
	@echo "  make setup                                  Install uv env + MLX dependencies"
	@echo "  make test                                   Run core unit tests (leakage, validation, split, ledger)"
	@echo "  make new-project NAME=<foo>                 Scaffold projects/<foo> from projects/_template"
	@echo "  make generate PROJECT=example N=4000        Generate synthetic training data via local teacher"
	@echo "  make filter   PROJECT=example               Validate schema/invariants, check eval leakage, split train/valid"
	@echo "  make train    PROJECT=example MODEL=qwen3-0.6b Run BF16 LoRA fine-tune via mlx_lm.lora"
	@echo "  make fuse     PROJECT=example RUN=<run-id>  Fuse LoRA adapter + quantize to 4-bit MLX + SHA-256 manifest"
	@echo "  make eval     PROJECT=example RUN=<run-id>  Serve fused model via mlx_lm.server & run project eval suite"
	@echo "  make publish  PROJECT=example RUN=<run-id>  Upload fused model to configured HF repo / destination"
	@echo "  make leaderboard                            Regenerate registry/LEADERBOARD.md from registry/runs.jsonl"

setup:
	uv sync --extra dev

test:
	uv run pytest -q

lint:
	uv run ruff check core projects tests

new-project:
	@test -n "$(NAME)" || (echo "Usage: make new-project NAME=<project-name>" && exit 1)
	uv run cutter-lm new-project "$(NAME)"

generate:
	uv run cutter-lm generate --project "$(PROJECT)" --count "$(N)" --seed "$(SEED)" $(if $(CATEGORIES),--categories "$(CATEGORIES)",)

filter:
	uv run cutter-lm filter --project "$(PROJECT)"

train:
	uv run cutter-lm train --project "$(PROJECT)" --model "$(MODEL)" $(if $(PRESET),--preset "$(PRESET)",)

fuse:
	uv run cutter-lm fuse --project "$(PROJECT)" --run "$(RUN)"

eval:
	uv run cutter-lm eval --project "$(PROJECT)" --run "$(RUN)"

publish:
	uv run cutter-lm publish --project "$(PROJECT)" --run "$(RUN)"

leaderboard:
	uv run cutter-lm leaderboard

dashboard:
	uv run cutter-lm dashboard --project "$(PROJECT)"
