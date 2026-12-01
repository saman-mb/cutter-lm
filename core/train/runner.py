from __future__ import annotations

import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from core.config import REPO_ROOT, ProjectConfig, load_preset


def _git_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO_ROOT,
            stderr=subprocess.DEVNULL,
        )
        return out.decode().strip()
    except Exception:  # noqa: BLE001
        return "uncommitted"


def run_lora_train(
    project: ProjectConfig,
    model_alias: str,
    *,
    preset_override: str | None = None,
    dry_run: bool = False,
) -> Path:
    """Launch BF16 LoRA fine-tuning via `mlx_lm.lora` and save run metadata."""
    spec = project.model_spec(model_alias)
    base_model = spec["base_model"]
    preset_name = preset_override or spec.get("preset", "lora_1.7b_bf16")
    preset = load_preset(preset_name)

    data_dir = project.data_dir / "processed"
    if not (data_dir / "train.jsonl").exists() or not (data_dir / "valid.jsonl").exists():
        raise FileNotFoundError(
            f"Processed dataset missing in {data_dir}. Run `make filter PROJECT={project.name}` first."
        )

    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    run_id = f"{stamp}-{project.name}-{model_alias}"
    run_dir = project.runs_dir / run_id
    adapter_dir = run_dir / "adapters"
    run_dir.mkdir(parents=True, exist_ok=True)

    lora_cfg: dict[str, Any] = {
        **preset,
        "model": base_model,
        "train": True,
        "data": str(data_dir),
        "adapter_path": str(adapter_dir),
    }
    if "train_overrides" in spec:
        lora_cfg.update(spec["train_overrides"])

    cfg_path = run_dir / "lora_config.yaml"
    cfg_path.write_text(yaml.safe_dump(lora_cfg, sort_keys=False))

    meta = {
        "run_id": run_id,
        "project": project.name,
        "model_alias": model_alias,
        "base_model": base_model,
        "preset": preset_name,
        "git_sha": _git_sha(),
        "created_at": datetime.now(UTC).isoformat(),
        "data_dir": str(data_dir),
        "adapter_dir": str(adapter_dir),
        "lora_config": str(cfg_path),
    }
    chat_template_args = spec.get("chat_template_args") or project.raw.get("train", {}).get("chat_template_args")
    if chat_template_args:
        meta["chat_template_args"] = chat_template_args
    (run_dir / "run.json").write_text(json.dumps(meta, indent=2) + "\n")

    if chat_template_args:
        cmd = [
            sys.executable,
            "-m",
            "core.train.lora_entry",
            "--chat-template-args",
            json.dumps(chat_template_args),
            "--",
            "--config",
            str(cfg_path),
        ]
    else:
        cmd = [sys.executable, "-m", "mlx_lm", "lora", "--config", str(cfg_path)]
    print(f"[train] run_id={run_id}")
    print(f"[train] cmd: {' '.join(cmd)}")
    if dry_run:
        return run_dir

    train_log = run_dir / "train.log"
    with train_log.open("w", encoding="utf-8") as lf:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            lf.write(line)
        rc = proc.wait()
    if rc != 0:
        raise subprocess.CalledProcessError(rc, cmd)
    return run_dir
