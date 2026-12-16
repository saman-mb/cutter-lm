# Distributed / non-MLX training backend (Transformers + PEFT LoRA)

> **STATUS: UNVERIFIED.** This backend has never been executed against a real
> torch installation, GPU cluster, or actual training run inside this repo's
> CI. It is provided as an optional, mock-tested code path. The default and
> only tested training backend remains `mlx_lm.lora` (see
> `core/train/runner.py`), which is unchanged by this feature. All version
> ranges, flags, and device notes below are best-effort and need validation
> on real hardware before trust.

## Overview

`core/train/backends.py::build_command` composes launch commands for
`core/train/peft_entry.py`, a lazy-import entry point around Hugging Face
`transformers.Trainer` + PEFT LoRA. It supports:

- Arbitrary Hugging Face causal-LM model ids (anything `AutoModelForCausalLM`
  loads that ships a tokenizer chat template).
- Single process, `torch.distributed.run` (torchrun) on one node, multi-node
  torchrun, or an external launcher (SLURM `srun`, MPI, etc.).
- CPU, CUDA, and ROCm devices (ROCm works through the standard CUDA torch
  build path; untested here). Optional DeepSpeed ZeRO-2/ZeRO-3 and FSDP.

Nothing is installed or required for the default flow: `torch`,
`transformers`, and `peft` are imported lazily inside `peft_entry`, so the
repo stays usable without them.

## Compatible package versions (unverified)

Targets Python 3.11+. The following ranges are *documented intent only* and
have not been validated in CI:

| Package       | Version range      | Notes                                        |
| ------------- | ------------------ | -------------------------------------------- |
| `torch`       | `>=2.4,<3`         | CPU / CUDA 12.x / ROCm 6.x builds            |
| `transformers`| `>=4.46,<5`        | `Trainer(processing_class=...)` requires ≥4.46 |
| `peft`        | `>=0.13,<0.15`     | `LoraConfig(target_modules="all-linear")`    |
| `accelerate`  | `>=1.0`            | Pulled in by transformers Trainer            |
| `deepspeed`   | `>=0.15` (optional)| Only needed for `--deepspeed` runs           |

## Command examples

Single process:

```bash
python -m core.train.backends  # not a CLI; use the Python API
```

```python
from pathlib import Path
from core.train.backends import build_command

cmd = build_command("Qwen/Qwen3-0.6B", Path("data/processed"), Path("runs/lora"), {})
# [sys.executable, "-m", "core.train.peft_entry", "--model", ..., ...]
```

Single node, 8 GPUs via torchrun (all topology flags emitted explicitly):

```python
cmd = build_command(
    "Qwen/Qwen3-1.7B",
    Path("data/processed"),
    Path("runs/lora"),
    {"launcher": "torchrun", "nproc_per_node": 8},
)
```

Two-node cluster, rank 1 of 2:

```python
cmd = build_command(
    model, data_dir, out_dir,
    {
        "launcher": "torchrun",
        "nproc_per_node": 8,
        "nnodes": 2,
        "node_rank": 1,
        "master_addr": "10.0.0.5",
        "master_port": 29500,
    },
)
```

External launcher (SLURM example; `peft_entry` still uses RANK/LOCAL_RANK
env vars, so the launcher must set them or use `torchrun` semantics):

```python
cmd = build_command(
    model, data_dir, out_dir,
    {"launcher": "external", "launcher_command": ["srun", "--gres=gpu:4"]},
)
```

DeepSpeed ZeRO-2 with a builtin preset (writes `deepspeed_zero2.json` into
the output dir), masked-prompt supervision, and best-checkpoint selection:

```python
cmd = build_command(
    model, data_dir, out_dir,
    {
        "launcher": "torchrun",
        "nproc_per_node": 4,
        "deepspeed": "zero2",   # or "zero3", or a path to your own config
        "seq_length": 4096,
        "batch_size": 2,
        "grad_accum": 16,
        "epochs": 3,
        "learning_rate": 1e-4,
        "lora_r": 16,
        "lora_alpha": 32,
        "bf16": True,
        "load_best": True,
        "resume_from_checkpoint": "runs/lora/checkpoint-500",
    },
)
```

## Options reference

Launcher keys: `launcher` (`"local"` default | `"torchrun"` | `"external"`),
`nproc_per_node` (1), `nnodes` (1), `node_rank` (0), `master_addr`
(`"127.0.0.1"`), `master_port` (29500), `launcher_command` (required for
`external`).

Training keys (all optional, forwarded as `peft_entry` flags): `seq_length`,
`batch_size`, `grad_accum`, `epochs`, `learning_rate`, `seed`, `lora_r`,
`lora_alpha`, `lora_dropout`, `target_modules` (default `all-linear`),
`bf16`, `fp16`, `chat_template_args` (dict passed to
`apply_chat_template`), `trust_remote_code`, `revision`,
`resume_from_checkpoint`, `save_steps`, `eval_steps`, `logging_steps`,
`eval_strategy`, `save_strategy`, `load_best`, `deepspeed` (`zero2`/`zero3`
preset or config path), `fsdp` (bool), `num_workers`. Unknown keys raise
`ValueError`. No GPU/memory caps are applied — sizing is entirely the
operator's responsibility.

## Data format

`<data-dir>/train.jsonl` and `<data-dir>/valid.jsonl`, one JSON object per
line:

```json
{"messages": [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
```

Tokenization uses the tokenizer chat template. Prompt tokens (everything
before the final assistant turn, plus the generation-prompt marker) are
masked with `-100` in labels, so loss is computed only on assistant tokens.
Sequences are truncated to `--seq-length`; examples whose supervised tokens
are truncated away are dropped. Padding is handled by
`DataCollatorForSeq2Seq(label_pad_token_id=-100)`, which preserves the
`-100` prompt masks and fills only pad positions in labels. (The commonly
seen `DataCollatorForLanguageModeling` overwrites labels with `input_ids`,
which would un-mask every prompt token, so it is deliberately not used.)

Checkpoints are written under `--output-dir` by the Trainer; `--load-best`
reloads the lowest-eval-loss checkpoint at the end. The final save uses
`Trainer.save_model`, which runs on **all** ranks so sharded state
(DeepSpeed ZeRO-3 / FSDP) is gathered before writing; the tokenizer is then
written rank-safely (rank 0 only, then a barrier).

## Limitations (read carefully)

- **Unverified end to end.** No CI job installs torch/transformers/peft; the
  test suite (`tests/test_backends.py`) mocks all third-party modules.
- Adapter saving writes only LoRA weights + config at the end of training.
  Intermediate Trainer checkpoints rely on transformers' PEFT checkpointing
  behavior, which varies across versions.
- FSDP support maps `--fsdp` to `fsdp="full_shard auto_wrap"` (a bare
  `"auto"` is not a valid FSDP transform). FSDP + PEFT is notoriously
  version-sensitive (often needs `use_orig_params=True` and careful
  target-module selection); expect to iterate. Not tested.
- DeepSpeed presets cover ZeRO stage 2/3 only; no optimizer offload configs.
- ROCm follows the CUDA code path via a HIP-enabled torch build; untested.
- Only `AutoModelForCausalLM` with a chat-template tokenizer is supported;
  models without a chat template fail fast with a clear error.
- The MLX backend (`mlx_lm.lora` via `core.train.runner`) remains the
  default, tested path and is fully independent of this module.