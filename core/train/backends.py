"""Build launch commands for the optional Transformers+PEFT LoRA backend.

The MLX training path (``core.train.runner`` / ``core.train.lora_entry``) is
the default and stays untouched; this module only composes commands for the
optional `core.train.peft_entry` backend, which runs on torch CPU/CUDA/ROCm
clusters via single-process, torchrun, or an external launcher.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

_LAUNCHER_KEYS = frozenset(
    {"launcher", "launcher_command", "nproc_per_node", "nnodes", "node_rank", "master_addr", "master_port"}
)

_TORCHRUN_DEFAULTS = {
    "nproc_per_node": 1,
    "nnodes": 1,
    "node_rank": 0,
    "master_addr": "127.0.0.1",
    "master_port": 29500,
}


def _flag(flag: str, value: Any, *, boolean: bool = False) -> list[str]:
    if boolean:
        return [flag] if value else []
    return [flag, str(value)]


def _training_flags(options: dict[str, Any]) -> list[str]:
    """Translate training options into peft_entry CLI flags (only keys present)."""
    parts: list[str] = []
    for key, value in options.items():
        if key in _LAUNCHER_KEYS:
            continue
        if key == "seq_length":
            parts += _flag("--seq-length", value)
        elif key == "batch_size":
            parts += _flag("--batch-size", value)
        elif key == "grad_accum":
            parts += _flag("--grad-accum", value)
        elif key == "epochs":
            parts += _flag("--epochs", value)
        elif key == "learning_rate":
            parts += _flag("--learning-rate", value)
        elif key == "seed":
            parts += _flag("--seed", value)
        elif key == "lora_r":
            parts += _flag("--lora-r", value)
        elif key == "lora_alpha":
            parts += _flag("--lora-alpha", value)
        elif key == "lora_dropout":
            parts += _flag("--lora-dropout", value)
        elif key == "target_modules":
            parts += _flag("--target-modules", value)
        elif key == "bf16":
            parts += _flag("--bf16", value, boolean=True)
        elif key == "fp16":
            parts += _flag("--fp16", value, boolean=True)
        elif key == "chat_template_args":
            if not isinstance(value, dict):
                raise ValueError("chat_template_args must be a dict")
            parts += _flag("--chat-template-args", json.dumps(value))
        elif key == "trust_remote_code":
            parts += _flag("--trust-remote-code", value, boolean=True)
        elif key == "revision":
            parts += _flag("--revision", value)
        elif key == "resume_from_checkpoint":
            parts += _flag("--resume-from-checkpoint", value)
        elif key == "save_steps":
            parts += _flag("--save-steps", value)
        elif key == "eval_steps":
            parts += _flag("--eval-steps", value)
        elif key == "logging_steps":
            parts += _flag("--logging-steps", value)
        elif key == "eval_strategy":
            parts += _flag("--eval-strategy", value)
        elif key == "save_strategy":
            parts += _flag("--save-strategy", value)
        elif key == "load_best":
            parts += _flag("--load-best", value, boolean=True)
        elif key == "deepspeed":
            parts += _flag("--deepspeed", value)
        elif key == "fsdp":
            parts += _flag("--fsdp", value, boolean=True)
        elif key == "num_workers":
            parts += _flag("--num-workers", value)
        else:
            raise ValueError(f"unknown backend option: {key!r}")
    return parts


def build_command(model: str, data_dir: Path, output_dir: Path, options: dict) -> list[str]:
    """Compose the command for the optional Transformers+PEFT LoRA backend.

    Supported ``options`` keys:

    Launcher:
      - ``launcher``: ``"local"`` (default, single process), ``"torchrun"``,
        or ``"external"`` (user-supplied launcher, e.g. SLURM ``srun``).
      - ``nproc_per_node``, ``nnodes``, ``node_rank``, ``master_addr``,
        ``master_port``: torchrun topology (defaults 1/1/0/127.0.0.1/29500,
        always emitted explicitly).
      - ``launcher_command``: list of launcher argv parts (required when
        ``launcher == "external"``).

    Training (all optional, forwarded to ``core.train.peft_entry``):
      ``seq_length``, ``batch_size``, ``grad_accum``, ``epochs``,
      ``learning_rate``, ``seed``, ``lora_r``, ``lora_alpha``,
      ``lora_dropout``, ``target_modules``, ``bf16``, ``fp16``,
      ``chat_template_args`` (dict), ``trust_remote_code``, ``revision``,
      ``resume_from_checkpoint``, ``save_steps``, ``eval_steps``,
      ``logging_steps``, ``eval_strategy``, ``save_strategy``, ``load_best``,
      ``deepspeed`` (``"zero2"``/``"zero3"`` preset or config path), ``fsdp``
      (bool), ``num_workers``.

    Unknown keys raise ``ValueError``; no resource caps are applied.
    """
    launcher = options.get("launcher", "local")
    if launcher not in {"local", "torchrun", "external"}:
        raise ValueError(f"unknown launcher {launcher!r}; expected local, torchrun, or external")

    peft_cmd = [
        sys.executable,
        "-m",
        "core.train.peft_entry",
        "--model",
        str(model),
        "--data-dir",
        str(data_dir),
        "--output-dir",
        str(output_dir),
        *_training_flags(options),
    ]

    if launcher == "local":
        return peft_cmd

    if launcher == "torchrun":
        topology = {k: options.get(k, default) for k, default in _TORCHRUN_DEFAULTS.items()}
        run_flags = [
            f"--nproc_per_node={topology['nproc_per_node']}",
            f"--nnodes={topology['nnodes']}",
            f"--node_rank={topology['node_rank']}",
            f"--master_addr={topology['master_addr']}",
            f"--master_port={topology['master_port']}",
        ]
        return [sys.executable, "-m", "torch.distributed.run", *run_flags, *peft_cmd]

    # external launcher
    launcher_command = options.get("launcher_command")
    if not launcher_command or not isinstance(launcher_command, (list, tuple)):
        raise ValueError("launcher 'external' requires a non-empty 'launcher_command' list")
    return [str(part) for part in launcher_command] + peft_cmd