"""Mock-only tests for the optional Transformers+PEFT LoRA backend.

These tests never import torch/transformers/peft, never train, and never hit
the network. All third-party modules are faked through ``sys.modules``.
"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import ClassVar

import pytest

from core.config import REPO_ROOT
from core.train import peft_entry
from core.train.backends import build_command

# ---------------------------------------------------------------------------
# build_command
# ---------------------------------------------------------------------------


def test_build_command_defaults_to_single_process_peft_entry():
    cmd = build_command("Qwen/Qwen3-0.6B", Path("data"), Path("out"), {})
    assert cmd[0] == sys.executable
    assert cmd[1:3] == ["-m", "core.train.peft_entry"]
    assert "--model" in cmd and "Qwen/Qwen3-0.6B" in cmd
    assert "--data-dir" in cmd and "--output-dir" in cmd
    # single-process default must not involve any launcher
    assert "torch.distributed.run" not in cmd
    assert not any("torchrun" in part for part in cmd)


def test_build_command_never_invokes_mlx():
    cmd = build_command("m", Path("d"), Path("o"), {"seq_length": 1024, "bf16": True})
    assert not any("mlx" in part.lower() for part in cmd)


def test_build_command_emits_training_option_flags():
    cmd = build_command(
        "m",
        Path("d"),
        Path("o"),
        {
            "seq_length": 4096,
            "batch_size": 2,
            "grad_accum": 8,
            "epochs": 1.5,
            "learning_rate": 1e-4,
            "seed": 7,
            "lora_r": 8,
            "lora_alpha": 16,
            "lora_dropout": 0.1,
            "target_modules": "q_proj,k_proj",
            "bf16": True,
            "trust_remote_code": True,
            "load_best": True,
            "fsdp": True,
            "num_workers": 4,
            "save_steps": 100,
            "eval_steps": 50,
            "logging_steps": 5,
            "resume_from_checkpoint": "/ckpt/step100",
            "deepspeed": "/cfg/ds_zero2.json",
            "chat_template_args": {"enable_thinking": False},
        },
    )
    joined = cmd
    def flag_value(flag: str) -> str:
        i = joined.index(flag)
        return joined[i + 1]

    assert flag_value("--seq-length") == "4096"
    assert flag_value("--batch-size") == "2"
    assert flag_value("--grad-accum") == "8"
    assert flag_value("--epochs") == "1.5"
    assert flag_value("--learning-rate") == "0.0001"
    assert flag_value("--seed") == "7"
    assert flag_value("--lora-r") == "8"
    assert flag_value("--lora-alpha") == "16"
    assert flag_value("--lora-dropout") == "0.1"
    assert flag_value("--target-modules") == "q_proj,k_proj"
    assert flag_value("--num-workers") == "4"
    assert flag_value("--save-steps") == "100"
    assert flag_value("--eval-steps") == "50"
    assert flag_value("--logging-steps") == "5"
    assert flag_value("--resume-from-checkpoint") == "/ckpt/step100"
    assert flag_value("--deepspeed") == "/cfg/ds_zero2.json"
    assert json.loads(flag_value("--chat-template-args")) == {"enable_thinking": False}
    assert "--bf16" in joined
    assert "--trust-remote-code" in joined
    assert "--load-best" in joined
    assert "--fsdp" in joined
    assert "--fp16" not in joined


def test_build_command_torchrun_cluster_flags_are_explicit():
    cmd = build_command(
        "m",
        Path("d"),
        Path("o"),
        {
            "launcher": "torchrun",
            "nproc_per_node": 8,
            "nnodes": 2,
            "node_rank": 1,
            "master_addr": "10.0.0.5",
            "master_port": 12355,
        },
    )
    assert cmd[0] == sys.executable
    assert cmd[1:4] == ["-m", "torch.distributed.run", "core.train.peft_entry"] or cmd[1:3] == ["-m", "torch.distributed.run"]
    assert f"--nproc_per_node={8}" in cmd
    assert f"--nnodes={2}" in cmd
    assert f"--node_rank={1}" in cmd
    assert "--master_addr=10.0.0.5" in cmd
    assert "--master_port=12355" in cmd
    # peft entry itself follows the launcher flags
    entry_idx = cmd.index("-m") + 1
    assert cmd[entry_idx] == "torch.distributed.run"
    assert "core.train.peft_entry" in cmd
    assert "--model" in cmd and "m" in cmd


def test_build_command_torchrun_defaults_are_still_explicit():
    cmd = build_command("m", Path("d"), Path("o"), {"launcher": "torchrun"})
    assert "--nproc_per_node=1" in cmd
    assert "--nnodes=1" in cmd
    assert "--node_rank=0" in cmd
    assert "--master_addr=127.0.0.1" in cmd
    assert "--master_port=29500" in cmd


def test_build_command_external_launcher_wraps_peft_entry():
    cmd = build_command(
        "m",
        Path("d"),
        Path("o"),
        {"launcher": "external", "launcher_command": ["srun", "--gres=gpu:4", "--ntasks=2"]},
    )
    assert cmd[:3] == ["srun", "--gres=gpu:4", "--ntasks=2"]
    tail = cmd[3:]
    assert tail[0] == sys.executable
    assert "core.train.peft_entry" in tail
    assert "--model" in tail


def test_build_command_external_launcher_requires_command():
    with pytest.raises(ValueError, match="launcher_command"):
        build_command("m", Path("d"), Path("o"), {"launcher": "external"})


def test_build_command_rejects_unknown_option():
    with pytest.raises(ValueError, match="unknown backend option"):
        build_command("m", Path("d"), Path("o"), {"launch_mode": "magic"})


def test_build_command_rejects_unknown_launcher():
    with pytest.raises(ValueError, match="launcher"):
        build_command("m", Path("d"), Path("o"), {"launcher": "slurm-direct"})


# ---------------------------------------------------------------------------
# peft_entry pure helpers
# ---------------------------------------------------------------------------


def test_peft_entry_parse_args_maps_flags(tmp_path: Path):
    data = tmp_path / "data"
    data.mkdir()
    (data / "train.jsonl").write_text('{"messages": []}\n', encoding="utf-8")
    args = peft_entry.parse_args(
        [
            "--model",
            "org/model",
            "--data-dir",
            str(data),
            "--output-dir",
            str(tmp_path / "out"),
            "--seq-length",
            "512",
            "--batch-size",
            "3",
            "--grad-accum",
            "2",
            "--epochs",
            "0.5",
            "--bf16",
            "--deepspeed",
            "zero2",
        ]
    )
    assert args.model == "org/model"
    assert args.seq_length == 512
    assert args.batch_size == 3
    assert args.grad_accum == 2
    assert args.epochs == 0.5
    assert args.bf16 is True
    assert args.deepspeed == "zero2"
    assert args.load_best is False


def test_peft_entry_load_examples_requires_valid_messages():
    rows = [{"messages": [{"role": "user", "content": "hi"}]}, {"nope": 1}]
    with pytest.raises(ValueError, match="messages"):
        peft_entry.load_examples(rows)


def test_peft_entry_tokenize_examples_masks_prompt_and_truncates():
    class StubTokenizer:
        def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False, **kwargs):
            ids = list(range(100, 100 + 2 * len(messages)))
            if add_generation_prompt:
                ids.append(200)
            return ids

    rows = [
        {
            "messages": [
                {"role": "system", "content": "s"},
                {"role": "user", "content": "u"},
                {"role": "assistant", "content": "a"},
            ]
        }
    ]
    # full = 6 ids (sys+user+assistant), prompt = 4 ids (sys+user) + marker
    out = peft_entry.tokenize_examples(rows, StubTokenizer(), max_seq_length=32)
    assert len(out) == 1
    ids = out[0]["input_ids"]
    labels = out[0]["labels"]
    assert out[0]["attention_mask"] == [1] * len(ids)
    assert labels[:5] == [-100] * 5  # prompt turns + generation marker masked
    assert labels[5] == ids[5]  # assistant reply supervised
    assert all(lab == -100 or lab == tok for lab, tok in zip(labels, ids))

    # truncation to seq length removes the assistant turn -> example dropped
    out_trunc = peft_entry.tokenize_examples(rows, StubTokenizer(), max_seq_length=5)
    assert out_trunc == []

    # trailing user turn has no supervision target -> dropped
    no_reply = [{"messages": [{"role": "user", "content": "u"}]}]
    assert peft_entry.tokenize_examples(no_reply, StubTokenizer(), max_seq_length=32) == []


def test_peft_entry_resolve_deepspeed_writes_builtin_configs(tmp_path: Path):
    out = tmp_path / "run"
    path = peft_entry.resolve_deepspeed("zero2", out)
    assert path is not None
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    assert cfg["zero_optimization"]["stage"] == 2
    path3 = peft_entry.resolve_deepspeed("zero3", out)
    cfg3 = json.loads(Path(path3).read_text(encoding="utf-8"))
    assert cfg3["zero_optimization"]["stage"] == 3
    # arbitrary strings are treated as user-supplied config paths
    assert peft_entry.resolve_deepspeed("/cfg/mine.json", out) == "/cfg/mine.json"
    assert peft_entry.resolve_deepspeed(None, out) is None


# ---------------------------------------------------------------------------
# peft_entry.run_training with faked torch / transformers / peft
# ---------------------------------------------------------------------------


class _FakeTrainingArguments:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


class _FakeTrainer:
    last: _FakeTrainer | None = None

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.args = kwargs["args"]
        self.train_resume_calls: list[object] = []
        self.save_model_calls: list[str] = []
        _FakeTrainer.last = self

    def train(self, resume_from_checkpoint=None):
        self.train_resume_calls.append(resume_from_checkpoint)

    def save_model(self, output_dir):
        self.save_model_calls.append(output_dir)


class _FakePeftModel:
    def __init__(self):
        self.saved: list[Path] = []

    def save_pretrained(self, path):
        self.saved.append(Path(path))


class _FakeTokenizer:
    chat_template = "{{ fake jinja template }}"

    def __init__(self):
        self.saved: list[Path] = []

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False, **kwargs):
        ids = list(range(100, 100 + 2 * len(messages)))
        if add_generation_prompt:
            ids.append(200)
        return ids

    def save_pretrained(self, path):
        self.saved.append(Path(path))


class _FakeAutoTokenizer:
    instance = _FakeTokenizer()

    @classmethod
    def from_pretrained(cls, name, **kwargs):
        return cls.instance


class _FakeAutoModelForCausalLM:
    instance = _FakePeftModel()
    last_from_pretrained_kwargs: ClassVar[dict] = {}

    @classmethod
    def from_pretrained(cls, name, **kwargs):
        _FakeAutoModelForCausalLM.last_from_pretrained_kwargs = kwargs
        return cls.instance


class _FakeDataCollatorForSeq2Seq:
    """Mimics ``DataCollatorForSeq2Seq`` label semantics: pre-existing
    ``labels`` (with ``-100`` prompt masks) are preserved verbatim and only
    padding positions are filled with ``label_pad_token_id``. The real
    ``DataCollatorForLanguageModeling`` instead overwrites labels with
    ``input_ids``, destroying the prompt mask, so it must not be used here.
    """

    def __init__(self, tokenizer=None, label_pad_token_id=-100, pad_to_multiple_of=None):
        self.tokenizer = tokenizer
        self.label_pad_token_id = label_pad_token_id
        self.pad_to_multiple_of = pad_to_multiple_of

    def __call__(self, features):
        longest = max(len(f["input_ids"]) for f in features)
        return {
            key: [list(f[key]) + [pad] * (longest - len(f[key])) for f in features]
            for key, pad in (("input_ids", 0), ("attention_mask", 0), ("labels", self.label_pad_token_id))
        }


@pytest.fixture()
def fake_ml_stack(monkeypatch: pytest.MonkeyPatch):
    """Inject fake torch/transformers/peft modules into sys.modules."""
    dist_mod = types.SimpleNamespace(
        is_available=lambda: False,
        is_initialized=lambda: False,
        barrier=lambda: None,
        get_rank=lambda: 0,
    )
    torch_mod = types.SimpleNamespace(bfloat16="bf16", float16="fp16", distributed=dist_mod)

    lora_configs: list[object] = []

    class _FakeLoraConfig:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            lora_configs.append(self)

    transformers_mod = types.SimpleNamespace(
        AutoTokenizer=_FakeAutoTokenizer,
        AutoModelForCausalLM=_FakeAutoModelForCausalLM,
        TrainingArguments=_FakeTrainingArguments,
        Trainer=_FakeTrainer,
        DataCollatorForSeq2Seq=_FakeDataCollatorForSeq2Seq,
    )
    peft_mod = types.SimpleNamespace(
        LoraConfig=_FakeLoraConfig,
        get_peft_model=lambda base, config: base,
    )
    monkeypatch.setitem(sys.modules, "torch", torch_mod)
    monkeypatch.setitem(sys.modules, "torch.distributed", dist_mod)
    monkeypatch.setitem(sys.modules, "transformers", transformers_mod)
    monkeypatch.setitem(sys.modules, "peft", peft_mod)
    monkeypatch.delenv("RANK", raising=False)
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    return types.SimpleNamespace(lora_configs=lora_configs, dist=dist_mod)


def _write_dataset(tmp_path: Path) -> tuple[Path, Path]:
    data = tmp_path / "data"
    data.mkdir()
    train = data / "train.jsonl"
    valid = data / "valid.jsonl"
    train.write_text(
        json.dumps({"messages": [{"role": "user", "content": "q1"}, {"role": "assistant", "content": "a1"}]}) + "\n"
        + json.dumps({"messages": [{"role": "user", "content": "q2"}, {"role": "assistant", "content": "a2"}]}) + "\n",
        encoding="utf-8",
    )
    valid.write_text(
        json.dumps({"messages": [{"role": "user", "content": "v1"}, {"role": "assistant", "content": "av1"}]}) + "\n",
        encoding="utf-8",
    )
    return data, tmp_path / "out"


class _DistinctIdsTokenizer:
    """Chat-template stub with role-specific token ids so prompt vs assistant
    tokens are distinguishable after collation. Non-assistant turns -> [1];
    the assistant turn renders as the generation marker [9] followed by
    reply tokens [2, 3], matching how a real template shares the marker
    between the prompt (``add_generation_prompt=True``) and full encoding.
    """

    chat_template = "{{ fake }}"

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False, **kwargs):
        ids: list[int] = []
        for message in messages:
            ids.extend([9, 2, 3] if message["role"] == "assistant" else [1])
        if add_generation_prompt:
            ids.append(9)
        return ids


def _write_variable_length_dataset(tmp_path: Path) -> Path:
    data = tmp_path / "data"
    data.mkdir()
    train = data / "train.jsonl"
    train.write_text(
        json.dumps({"messages": [{"role": "user", "content": "q1"}, {"role": "assistant", "content": "a1"}]}) + "\n"
        + json.dumps(
            {
                "messages": [
                    {"role": "system", "content": "s"},
                    {"role": "user", "content": "q2"},
                    {"role": "assistant", "content": "a2"},
                ]
            }
        )
        + "\n",
        encoding="utf-8",
    )
    return data


def test_run_training_builds_trainer_and_lora_from_fakes(fake_ml_stack, tmp_path: Path, monkeypatch):
    monkeypatch.setattr(_FakeAutoTokenizer, "instance", _FakeTokenizer())
    _FakeAutoModelForCausalLM.instance = _FakePeftModel()
    data, out = _write_dataset(tmp_path)

    argv = [
        "--model", "org/model", "--data-dir", str(data), "--output-dir", str(out),
        "--seq-length", "1024", "--batch-size", "2", "--grad-accum", "4",
        "--epochs", "2", "--seed", "11", "--bf16",
        "--lora-r", "8", "--lora-alpha", "16", "--lora-dropout", "0.05",
        "--deepspeed", "zero2", "--load-best", "--save-steps", "50", "--eval-steps", "25",
    ]
    peft_entry.main(argv)

    # LoRA config
    assert len(fake_ml_stack.lora_configs) == 1
    lora_kwargs = fake_ml_stack.lora_configs[0].kwargs
    assert lora_kwargs["r"] == 8
    assert lora_kwargs["lora_alpha"] == 16
    assert lora_kwargs["lora_dropout"] == 0.05
    assert lora_kwargs["task_type"] == "CAUSAL_LM"

    # model loaded with bf16 dtype
    assert _FakeAutoModelForCausalLM.last_from_pretrained_kwargs["torch_dtype"] == "bf16"

    # Trainer wiring
    trainer = _FakeTrainer.last
    assert trainer is not None
    targs = trainer.kwargs["args"].kwargs
    assert targs["output_dir"] == str(out)
    assert targs["num_train_epochs"] == 2
    assert targs["per_device_train_batch_size"] == 2
    assert targs["gradient_accumulation_steps"] == 4
    assert targs["seed"] == 11
    assert targs["bf16"] is True
    assert targs["load_best_model_at_end"] is True
    assert targs["metric_for_best_model"] == "loss"
    assert Path(targs["deepspeed"]).is_file()
    assert json.loads(Path(targs["deepspeed"]).read_text(encoding="utf-8"))["zero_optimization"]["stage"] == 2
    assert len(trainer.kwargs["train_dataset"]) == 2
    assert len(trainer.kwargs["eval_dataset"]) == 1
    assert trainer.kwargs["processing_class"] is _FakeAutoTokenizer.instance

    # train + resume passthrough + final save wiring
    assert trainer.train_resume_calls == [None]
    assert trainer.save_model_calls == [str(out)]
    assert _FakeAutoTokenizer.instance.saved == [out]


def test_run_training_uses_seq2seq_collator_preserving_prompt_masks(fake_ml_stack, tmp_path: Path, monkeypatch):
    """DataCollatorForLanguageModeling overwrites labels with input_ids, which
    would un-mask every prompt token. The Seq2Seq collator must preserve the
    ``-100`` prompt masks and pad labels only at padded positions."""
    monkeypatch.setattr(_FakeAutoTokenizer, "instance", _FakeTokenizer())
    data = _write_variable_length_dataset(tmp_path)
    out = tmp_path / "out"

    peft_entry.main(["--model", "mock-only", "--data-dir", str(data), "--output-dir", str(out)])

    collator = _FakeTrainer.last.kwargs["data_collator"]
    assert isinstance(collator, _FakeDataCollatorForSeq2Seq)
    assert collator.label_pad_token_id == -100
    assert collator.tokenizer is _FakeAutoTokenizer.instance

    tokenizer = _DistinctIdsTokenizer()
    examples = peft_entry.tokenize_examples(
        peft_entry.load_examples(peft_entry.read_jsonl(data / "train.jsonl")), tokenizer, max_seq_length=64
    )
    batch = collator(examples)

    # non-assistant turns -> [1], assistant turn -> [9, 2, 3] (marker + reply).
    # short example [1, 9, 2, 3] pads to length 5; long example [1, 1, 9, 2, 3].
    short, long = batch["input_ids"]
    assert long == [1, 1, 9, 2, 3]
    assert short == [1, 9, 2, 3, 0]
    assert batch["attention_mask"] == [[1, 1, 1, 1, 0], [1, 1, 1, 1, 1]]
    # prompt tokens (plus generation marker) stay masked after collation ...
    assert batch["labels"][0][:2] == [-100, -100]
    assert batch["labels"][1][:3] == [-100, -100, -100]
    # ... assistant reply tokens are supervised and equal the input ids ...
    assert batch["labels"][0][2:4] == short[2:4] == [2, 3]
    assert batch["labels"][1][3:] == long[3:] == [2, 3]
    # ... and only the pad position carries the label pad id.
    assert batch["labels"][0][4:] == [-100]


def test_run_training_passes_resume_checkpoint(fake_ml_stack, tmp_path: Path, monkeypatch):
    monkeypatch.setattr(_FakeAutoTokenizer, "instance", _FakeTokenizer())
    data, out = _write_dataset(tmp_path)
    ckpt = tmp_path / "checkpoint-100"
    peft_entry.main(
        [
            "--model", "org/model",
            "--data-dir", str(data),
            "--output-dir", str(out),
            "--resume-from-checkpoint", str(ckpt),
        ]
    )
    trainer = _FakeTrainer.last
    assert trainer.train_resume_calls == [str(ckpt)]


def test_save_final_adapter_and_tokenizer_is_rank_safe(fake_ml_stack, tmp_path: Path, monkeypatch):
    """trainer.save_model must run on every rank (sharded state gathering);
    only rank 0 writes the tokenizer files."""
    out = tmp_path / "adapters"
    tokenizer = _FakeTokenizer()

    trainer = _FakeTrainer(args=_FakeTrainingArguments(output_dir=str(out)))
    monkeypatch.setenv("RANK", "0")
    peft_entry.save_final_adapter_and_tokenizer(trainer, out, tokenizer)
    assert trainer.save_model_calls == [str(out)]
    assert tokenizer.saved == [out]

    trainer2 = _FakeTrainer(args=_FakeTrainingArguments(output_dir=str(out)))
    tokenizer2 = _FakeTokenizer()
    monkeypatch.setenv("RANK", "1")
    peft_entry.save_final_adapter_and_tokenizer(trainer2, out, tokenizer2)
    assert trainer2.save_model_calls == [str(out)]
    assert tokenizer2.saved == []


def test_run_training_fsdp_uses_full_shard_auto_wrap(fake_ml_stack, tmp_path: Path, monkeypatch):
    monkeypatch.setattr(_FakeAutoTokenizer, "instance", _FakeTokenizer())
    data, out = _write_dataset(tmp_path)
    peft_entry.main(
        ["--model", "m", "--data-dir", str(data), "--output-dir", str(out), "--fsdp"]
    )
    targs = _FakeTrainer.last.kwargs["args"].kwargs
    assert targs["fsdp"] == "full_shard auto_wrap"

    out2 = tmp_path / "out-nofsdp"
    peft_entry.main(["--model", "m", "--data-dir", str(data), "--output-dir", str(out2)])
    assert "fsdp" not in _FakeTrainer.last.kwargs["args"].kwargs


def test_run_training_requires_chat_template(fake_ml_stack, tmp_path: Path, monkeypatch):
    class NoTemplateTokenizer(_FakeTokenizer):
        chat_template = None

    monkeypatch.setattr(_FakeAutoTokenizer, "instance", NoTemplateTokenizer())
    data, out = _write_dataset(tmp_path)
    with pytest.raises(ValueError, match="chat template"):
        peft_entry.main(["--model", "m", "--data-dir", str(data), "--output-dir", str(out)])


def test_run_training_fails_without_dataset(fake_ml_stack, tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        peft_entry.main(
            [
                "--model", "m",
                "--data-dir", str(tmp_path / "missing"),
                "--output-dir", str(tmp_path / "out"),
            ]
        )


# ---------------------------------------------------------------------------
# docs
# ---------------------------------------------------------------------------


def test_distributed_docs_mark_backend_unverified():
    doc = REPO_ROOT / "docs" / "distributed.md"
    assert doc.is_file()
    text = doc.read_text(encoding="utf-8").lower()
    assert "unverified" in text
    assert "torch.distributed.run" in text
    assert "deepspeed" in text