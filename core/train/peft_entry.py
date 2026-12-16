"""Optional Transformers+PEFT LoRA training entry point (torch CPU/CUDA/ROCm).

This module is the target of ``core.train.backends.build_command``. It is the
only place where ``torch``, ``transformers``, and ``peft`` are imported, and
every third-party import is lazy so the module (and its tests) stay importable
without those packages installed. The MLX training path is untouched.

Data contract: ``<data-dir>/train.jsonl`` and ``<data-dir>/valid.jsonl``, one
JSON object per line with a ``messages`` list of
``{"role": ..., "content": ...}`` turns. Examples are tokenized with the
tokenizer chat template; prompt tokens are masked in labels ( supervised loss
only on assistant turns ) and sequences are truncated to ``--seq-length``.

Status: unverified against real training runs in this repo (see
``docs/distributed.md`` for compatible package versions and limitations).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Transformers+PEFT LoRA fine-tuning (optional backend)")
    parser.add_argument("--model", required=True, help="Hugging Face model id or local path")
    parser.add_argument("--data-dir", required=True, type=Path, help="Directory with train.jsonl / valid.jsonl")
    parser.add_argument("--output-dir", required=True, type=Path, help="Checkpoint and adapter output directory")
    parser.add_argument("--seq-length", type=int, default=2048, help="Max tokenized sequence length")
    parser.add_argument("--batch-size", type=int, default=4, help="Per-device train/eval batch size")
    parser.add_argument("--grad-accum", type=int, default=1, help="Gradient accumulation steps")
    parser.add_argument("--epochs", type=float, default=3.0, help="Number of training epochs")
    parser.add_argument("--learning-rate", type=float, default=2e-4, help="Adam learning rate")
    parser.add_argument("--seed", type=int, default=42, help="Global seed")
    parser.add_argument("--lora-r", type=int, default=16, help="LoRA rank")
    parser.add_argument("--lora-alpha", type=int, default=32, help="LoRA alpha")
    parser.add_argument("--lora-dropout", type=float, default=0.05, help="LoRA dropout")
    parser.add_argument(
        "--target-modules",
        default="all-linear",
        help="Comma-separated module names or 'all-linear'",
    )
    parser.add_argument("--bf16", action="store_true", help="Use bfloat16 weights/compute")
    parser.add_argument("--fp16", action="store_true", help="Use float16 (incompatible with --bf16)")
    parser.add_argument("--chat-template-args", default="{}", help="JSON dict of apply_chat_template defaults")
    parser.add_argument("--trust-remote-code", action="store_true", help="Pass trust_remote_code to from_pretrained")
    parser.add_argument("--revision", default=None, help="Model revision to load")
    parser.add_argument(
        "--resume-from-checkpoint",
        default=None,
        help="Checkpoint directory (or 'latest' semantics via Trainer) to resume from",
    )
    parser.add_argument("--save-steps", type=int, default=500, help="Save a checkpoint every N steps")
    parser.add_argument("--eval-steps", type=int, default=250, help="Evaluate every N steps")
    parser.add_argument("--logging-steps", type=int, default=10, help="Log every N steps")
    parser.add_argument("--eval-strategy", default=None, help="Trainer eval strategy ('steps' or 'no')")
    parser.add_argument("--save-strategy", default="steps", help="Trainer save strategy")
    parser.add_argument("--load-best", action="store_true", help="Load best checkpoint by eval loss at the end")
    parser.add_argument(
        "--deepspeed",
        default=None,
        help="DeepSpeed config path, or builtin preset 'zero2'/'zero3'",
    )
    parser.add_argument(
        "--fsdp",
        action="store_true",
        help="Enable FSDP with 'full_shard auto_wrap' (see docs limitations)",
    )
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader worker processes")
    args = parser.parse_args(argv)
    if args.bf16 and args.fp16:
        parser.error("--bf16 and --fp16 are mutually exclusive")
    return args


# ---------------------------------------------------------------------------
# dataset helpers (pure; no third-party imports)
# ---------------------------------------------------------------------------


def load_examples(rows: list[Any]) -> list[dict]:
    """Validate raw JSONL rows into ``{"messages": [...]}`` examples."""
    examples: list[dict] = []
    for i, row in enumerate(rows):
        messages = row.get("messages") if isinstance(row, dict) else None
        if not isinstance(messages, list) or not messages:
            raise ValueError(f"row {i}: missing non-empty 'messages' list")
        examples.append({"messages": messages})
    return examples


def read_jsonl(path: Path) -> list[Any]:
    rows = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def tokenize_examples(
    examples: list[dict],
    tokenizer: Any,
    max_seq_length: int,
    chat_template_args: dict | None = None,
) -> list[dict[str, list[int]]]:
    """Tokenize chat examples with masking: loss only on assistant turns.

    Returns Trainer-ready dicts of ``input_ids``/``attention_mask``/``labels``.
    Padding is left to the data collator (``DataCollatorForSeq2Seq`` pads
    label positions with ``-100`` and preserves these prompt masks). Examples
    whose supervised tokens are fully truncated away are dropped.
    """
    cta = dict(chat_template_args or {})
    out: list[dict[str, list[int]]] = []
    for ex in examples:
        messages = ex["messages"]
        full_ids = tokenizer.apply_chat_template(messages, tokenize=True, **cta)
        if not messages or messages[-1].get("role") != "assistant":
            # only assistant turns are supervised; a trailing user turn has
            # nothing to learn from
            continue
        prompt_ids = tokenizer.apply_chat_template(messages[:-1], tokenize=True, add_generation_prompt=True, **cta)
        prompt_len = min(len(prompt_ids), len(full_ids))
        if prompt_len >= max_seq_length:
            continue
        full_ids = full_ids[:max_seq_length]
        labels = [-100] * prompt_len + full_ids[prompt_len:]
        if all(label == -100 for label in labels):
            continue
        out.append(
            {
                "input_ids": full_ids,
                "attention_mask": [1] * len(full_ids),
                "labels": labels,
            }
        )
    return out


def resolve_deepspeed(value: str | None, output_dir: Path) -> str | None:
    """Map ``zero2``/``zero3`` presets to generated configs; else pass through."""
    if value is None:
        return None
    presets = {
        "zero2": {"zero_optimization": {"stage": 2}},
        "zero3": {"zero_optimization": {"stage": 3}},
    }
    if value in presets:
        output_dir.mkdir(parents=True, exist_ok=True)
        path = output_dir / f"deepspeed_{value}.json"
        path.write_text(json.dumps(presets[value], indent=2) + "\n", encoding="utf-8")
        return str(path)
    return value


# ---------------------------------------------------------------------------
# distributed helpers
# ---------------------------------------------------------------------------


def _dist_module() -> Any:
    """Return ``torch.distributed`` if importable, else None."""
    try:
        import torch.distributed as dist
    except ImportError:
        return None
    if not dist.is_available():
        return None
    return dist


def is_main_process() -> bool:
    """True on the single process or distributed global rank 0."""
    dist = _dist_module()
    if dist is not None and dist.is_initialized():
        return dist.get_rank() == 0
    return int(os.environ.get("RANK", "0")) == 0


def wait_for_all() -> None:
    """Barrier across ranks when an initialized process group exists."""
    dist = _dist_module()
    if dist is not None and dist.is_initialized():
        dist.barrier()


def save_final_adapter_and_tokenizer(trainer: Any, output_dir: Path, tokenizer: Any) -> None:
    """Persist final artifacts after training.

    ``trainer.save_model`` must run on every rank: under DeepSpeed ZeRO-3 or
    FSDP each process holds only a shard of the parameters, and the Trainer
    performs the state gathering before writing. The tokenizer is plain files,
    so only rank 0 writes it, then all ranks wait at a barrier.
    """
    trainer.save_model(str(output_dir))
    if is_main_process():
        output_dir.mkdir(parents=True, exist_ok=True)
        tokenizer.save_pretrained(output_dir)
    wait_for_all()


# ---------------------------------------------------------------------------
# training orchestration
# ---------------------------------------------------------------------------


def _resolve_dtype(args: argparse.Namespace) -> Any:
    import torch

    if args.bf16:
        return torch.bfloat16
    if args.fp16:
        return torch.float16
    return None


def _init_process_group() -> None:
    """Initialize the default process group under torchrun (env-driven)."""
    if not (os.environ.get("RANK") or os.environ.get("LOCAL_RANK")):
        return
    import torch
    import torch.distributed as dist

    if dist.is_initialized():
        return
    backend = "nccl" if torch.cuda.is_available() else "gloo"
    dist.init_process_group(backend=backend)


def run_training(args: argparse.Namespace) -> None:
    """Load model+LoRA, train with HF Trainer, save adapter rank-safely."""
    from peft import LoraConfig, get_peft_model
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        DataCollatorForSeq2Seq,
        Trainer,
        TrainingArguments,
    )

    data_dir: Path = args.data_dir
    train_path = data_dir / "train.jsonl"
    valid_path = data_dir / "valid.jsonl"
    if not train_path.is_file():
        raise FileNotFoundError(f"missing dataset file: {train_path}")

    chat_template_args = json.loads(args.chat_template_args)
    if not isinstance(chat_template_args, dict):
        raise TypeError("--chat-template-args must decode to a JSON object")

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=args.trust_remote_code)
    if not getattr(tokenizer, "chat_template", None):
        raise ValueError(
            f"tokenizer for {args.model!r} has no chat template; cannot mask prompts. "
            "Pick a chat-tuned model or extend this entry point."
        )

    train_examples = tokenize_examples(
        load_examples(read_jsonl(train_path)), tokenizer, args.seq_length, chat_template_args
    )
    eval_examples: list[dict[str, list[int]]] = []
    if valid_path.is_file():
        eval_examples = tokenize_examples(load_examples(read_jsonl(valid_path)), tokenizer, args.seq_length, chat_template_args)

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=_resolve_dtype(args),
        trust_remote_code=args.trust_remote_code,
        revision=args.revision,
    )
    target_modules: list[str] | str = [m.strip() for m in args.target_modules.split(",") if m.strip()]
    if len(target_modules) == 1:
        target_modules = target_modules[0]
    peft_model = get_peft_model(
        model,
        LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=target_modules,
            task_type="CAUSAL_LM",
        ),
    )

    _init_process_group()

    training_kwargs: dict[str, Any] = {
        "output_dir": str(args.output_dir),
        "num_train_epochs": args.epochs,
        "per_device_train_batch_size": args.batch_size,
        "per_device_eval_batch_size": args.batch_size,
        "gradient_accumulation_steps": args.grad_accum,
        "learning_rate": args.learning_rate,
        "seed": args.seed,
        "logging_steps": args.logging_steps,
        "save_steps": args.save_steps,
        "eval_steps": args.eval_steps,
        "save_strategy": args.save_strategy,
        "eval_strategy": args.eval_strategy or ("steps" if eval_examples else "no"),
        "load_best_model_at_end": bool(args.load_best) and bool(eval_examples),
        "metric_for_best_model": "loss",
        "greater_is_better": False,
        "bf16": args.bf16,
        "fp16": args.fp16,
        "dataloader_num_workers": args.num_workers,
        "report_to": "none",
    }
    deepspeed_path = resolve_deepspeed(args.deepspeed, args.output_dir)
    if deepspeed_path:
        training_kwargs["deepspeed"] = deepspeed_path
    if args.fsdp:
        # fsdp="auto" alone is not a valid transform; full_shard +
        # auto_wrap is the only combination that shards a LoRA-wrapped model.
        training_kwargs["fsdp"] = "full_shard auto_wrap"

    trainer = Trainer(
        model=peft_model,
        args=TrainingArguments(**training_kwargs),
        train_dataset=train_examples,
        eval_dataset=eval_examples or None,
        # DataCollatorForSeq2Seq keeps the -100 prompt masks produced by
        # tokenize_examples and pads labels only at pad positions;
        # DataCollatorForLanguageModeling would overwrite labels with input_ids.
        data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer, label_pad_token_id=-100),
        processing_class=tokenizer,
    )
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)

    save_final_adapter_and_tokenizer(trainer, args.output_dir, tokenizer)
    wait_for_all()


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    try:
        run_training(args)
    finally:
        dist = _dist_module()
        if dist is not None and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    sys.exit(main())