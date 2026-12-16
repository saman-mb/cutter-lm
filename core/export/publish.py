"""Privacy-preserving Hugging Face publication packages.

`prepare_package` stages a fresh local package built from explicit file
allowlists: no symlinks, no raw data, no logs, no private examples, and no
local paths or credentials. `publish_package` performs the explicit,
private-by-default upload to HF Hub. Preparation never touches the network.
"""

from __future__ import annotations

import json
import shutil
import struct
from pathlib import Path
from typing import Any

import yaml

from core import config as core_config
from core.config import ProjectConfig
from core.registry.ledger import load_runs

REPO_TYPES = ("model", "dataset", "space")

# Explicit allowlists: only these suffixes may ever enter a publication package.
MODEL_FILES = {
    "config.json", "generation_config.json", "manifest.json", "chat_template.jinja",
    "tokenizer.json", "tokenizer_config.json", "tokenizer.model", "special_tokens_map.json",
    "merges.txt", "vocab.json", "added_tokens.json", "model.safetensors.index.json",
}
DATASET_FILE_SUFFIXES = {".jsonl", ".json", ".csv", ".md"}
TEXT_FILE_SUFFIXES = {".md", ".html", ".json", ".jsonl", ".csv", ".txt", ".yaml", ".yml"}

# publish_cfg keys that are safe to surface on a model card.
CARD_TEXT_KEYS = ("purpose", "limitations", "inference", "hardware", "reproduction", "license")

# Training hyperparameters safe to publish (never path-bearing keys like model/data/adapter_path).
SAFE_TRAINING_KEYS = {
    "fine_tune_type",
    "num_layers",
    "batch_size",
    "iters",
    "epochs",
    "num_epochs",
    "val_batches",
    "learning_rate",
    "steps_per_report",
    "steps_per_eval",
    "save_every",
    "max_seq_length",
    "mask_prompt",
    "grad_checkpoint",
    "seed",
    "lora_parameters",
}

# Content markers that must never appear in a staged package.
PRIVATE_CONTENT_MARKERS = (
    "127.0.0.1",
    "localhost",
    "file://",
    "hf_token",
    "HF_TOKEN",
    "Bearer ",
    "api_key",
    "BEGIN OPENSSH",
)

MAX_SPACE_EXAMPLES = 100

_PNG_SAFE_CHUNKS = {b"IHDR", b"PLTE", b"tRNS", b"gAMA", b"cHRM", b"IDAT", b"IEND"}


class PublishPrivacyError(RuntimeError):
    """Raised when a package would ship content that fails the privacy guards."""


def _create_hf_api():
    """Lazily construct the HF API client; tests replace this factory, never the network."""
    from huggingface_hub import HfApi

    return HfApi()


def _require_fused_dir(meta: dict[str, Any], run_id: str) -> Path:
    """Validate fused_model_dir before any Path conversion; blank/missing is a hard error."""
    raw = meta.get("fused_model_dir")
    if raw is None or not str(raw).strip():
        raise ValueError(
            f"Run '{run_id}' has no fused_model_dir recorded. "
            f"Run `make fuse PROJECT={meta.get('project', '?')} RUN={run_id}` first."
        )
    fused = Path(str(raw).strip())
    if not fused.is_dir():
        raise FileNotFoundError(
            f"Fused model not found for run '{run_id}'. "
            f"Run `make fuse PROJECT={meta.get('project', '?')} RUN={run_id}` first."
        )
    return fused


def _fresh_stage_dir(project: ProjectConfig, kind: str, run_id: str) -> Path:
    base = project.artifacts_dir / "publish" / f"{kind}-{run_id}"
    if base.exists():
        shutil.rmtree(base)
    base.mkdir(parents=True)
    return base


def _stage_allowlisted(src_dir: Path, dst_dir: Path, suffixes: set[str]) -> list[Path]:
    """Copy only allowlisted, non-hidden, non-symlink files, preserving relative layout."""
    copied: list[Path] = []
    for src in sorted(src_dir.rglob("*")):
        if src.is_symlink() or not src.is_file():
            continue
        rel = src.relative_to(src_dir)
        if any(part.startswith(".") for part in rel.parts):
            continue
        if src.suffix.lower() not in suffixes:
            continue
        dest = dst_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest)
        copied.append(dest)
    return copied


def _sanitize_png(src: Path, dst: Path) -> bool:
    """Keep only PNG-critical chunks so metadata (paths, hostnames) never ships."""
    data = src.read_bytes()
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        return False
    out = bytearray(data[:8])
    pos = 8
    while pos + 8 <= len(data):
        (length,) = struct.unpack(">I", data[pos : pos + 4])
        ctype = data[pos + 4 : pos + 8]
        end = pos + 12 + length
        if end > len(data) or length > 2**31 - 1:
            break
        if ctype in _PNG_SAFE_CHUNKS:
            out += data[pos:end]
        pos = end
    dst.write_bytes(bytes(out))
    return True


def _measured_scalar_metrics(run_id: str) -> dict[str, float]:
    """Latest ledger record for this run, keeping only scalar metrics."""
    for record in reversed(load_runs(repo_root=core_config.REPO_ROOT)):
        if record.get("run_id") != run_id:
            continue
        metrics: dict[str, float] = {}
        for key, value in (record.get("metrics") or {}).items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                continue
            metrics[key] = value
        return metrics
    return {}


def _training_settings(run_dir: Path) -> dict[str, Any]:
    """Whitelisted hyperparameters from lora_config.yaml; path-bearing keys never pass."""
    cfg_path = run_dir / "lora_config.yaml"
    if not cfg_path.is_file() or cfg_path.is_symlink():
        return {}
    cfg = yaml.safe_load(cfg_path.read_text()) or {}
    out: dict[str, Any] = {}
    for key in sorted(SAFE_TRAINING_KEYS):
        if key not in cfg:
            continue
        value = cfg[key]
        if isinstance(value, str):
            if key == "fine_tune_type":
                out[key] = value
            continue
        if isinstance(value, dict):
            if value and all(isinstance(v, (int, float, bool)) for v in value.values()):
                out[key] = value
            continue
        if isinstance(value, (int, float, bool)):
            out[key] = value
    return out


def _dataset_counts(meta: dict[str, Any]) -> dict[str, int]:
    data_dir = meta.get("data_dir")
    counts: dict[str, int] = {}
    if not data_dir:
        return counts
    for split in ("train", "valid"):
        path = Path(str(data_dir)) / f"{split}.jsonl"
        if path.is_file() and not path.is_symlink():
            counts[split] = sum(1 for line in path.read_text().splitlines() if line.strip())
    return counts


def _quantization_info(project: ProjectConfig, fused_dir: Path) -> dict[str, Any]:
    manifest_path = fused_dir / "manifest.json"
    manifest: dict[str, Any] = {}
    if manifest_path.is_file() and not manifest_path.is_symlink():
        try:
            manifest = json.loads(manifest_path.read_text())
        except json.JSONDecodeError:
            manifest = {}
    bits = manifest.get("quantize_bits") or project.export_cfg.get("quantize_bits")
    group = manifest.get("quantize_group_size") or project.export_cfg.get("quantize_group_size")
    return {"bits": bits, "group_size": group, "total_mb": manifest.get("total_mb")}


def _stage_public_dataset(src: Path, dst: Path) -> dict[str, int]:
    src = Path(src)
    if not src.is_dir() or src.is_symlink():
        raise ValueError(f"public_dataset must be an explicit directory of shareable data: {src}")
    counts: dict[str, int] = {}
    for dest in _stage_allowlisted(src, dst, DATASET_FILE_SUFFIXES):
        if dest.suffix.lower() in {".jsonl", ".json", ".csv"}:
            counts[dest.name] = sum(1 for line in dest.read_text().splitlines() if line.strip())
    return counts


def _field(value: Any) -> str:
    if value is None or (isinstance(value, str) and not value.strip()):
        return "unknown"
    return str(value)


def _metrics_section(metrics: dict[str, float], has_benchmark: bool) -> str:
    lines = []
    if metrics:
        lines.append("| Metric | Value |")
        lines.append("| :--- | ---: |")
        for key, value in metrics.items():
            lines.append(f"| `{key}` | {value} |")
    else:
        lines.append("- unknown")
    if has_benchmark:
        lines.append("")
        lines.append("![benchmark](benchmark.png)")
    return "\n".join(lines)


def _model_card(
    *,
    project: ProjectConfig,
    meta: dict[str, Any],
    quant: dict[str, Any],
    metrics: dict[str, float],
    counts: dict[str, int],
    training: dict[str, Any],
    has_benchmark: bool,
    dataset_staged: bool,
) -> str:
    pub = project.publish_cfg
    method = "LoRA fine-tuning (mlx_lm)" if training.get("fine_tune_type") == "lora" else None
    training_lines = (
        "\n".join(f"- `{key}`: {value}" for key, value in training.items())
        if training
        else "- unknown"
    )
    data_lines = [
        f"- Train samples: {_field(counts.get('train'))}",
        f"- Validation samples: {_field(counts.get('valid'))}",
        (
            "- Origin: synthetic dataset for this project, teacher-generated and quality-filtered "
            "by the repo pipeline."
            if counts
            else "- Origin: unknown"
        ),
    ]
    if dataset_staged:
        data_lines.append("- A curated, explicitly selected shareable subset ships under `dataset/`.")
    quant_str = (
        f"{quant['bits']}-bit MLX (group size {quant['group_size']})"
        if quant.get("bits") and quant.get("group_size")
        else "unknown"
    )
    size_str = f"{quant['total_mb']} MB" if quant.get("total_mb") else "unknown"
    frontmatter_license = _field(pub.get("license"))
    return f"""---
base_model: {_field(meta.get('base_model'))}
license: {frontmatter_license}
---

# {project.name} / {_field(meta.get('model_alias'))}

Fields that were not explicitly configured are marked `unknown`.

## Model details
- Base model: {_field(meta.get('base_model'))}
- Base revision (git sha): {_field(meta.get('git_sha'))}
- Method: {_field(method)}
- Quantization: {quant_str}
- Package size: {size_str}

## Purpose
{_field(pub.get('purpose'))}

## Limitations
{_field(pub.get('limitations'))}

## Training data
{chr(10).join(data_lines)}

## Training settings
{training_lines}

## Evaluation
{_metrics_section(metrics, has_benchmark)}

## Hardware
{_field(pub.get('hardware'))}

## Reproduction
{_field(pub.get('reproduction'))}
- Training preset: {_field(meta.get('preset'))}
- Source revision: {_field(meta.get('git_sha'))}

## Inference
{_field(pub.get('inference'))}

## License & attribution
{_field(pub.get('license'))}
"""


def _space_index_html(project: ProjectConfig, model_alias: str) -> str:
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>{project.name} demo</title>
<style>
body {{ font-family: system-ui, sans-serif; max-width: 40rem; margin: 2rem auto; }}
.row {{ border-bottom: 1px solid #ddd; padding: 0.5rem 0; }}
.q {{ font-weight: 600; }}
</style>
</head>
<body>
<h1>{project.name} ({model_alias})</h1>
<p>Static demo rendered from public examples.</p>
<div id="examples"></div>
<script>
fetch('examples.json')
  .then((r) => r.json())
  .then((rows) => {{
    const root = document.getElementById('examples');
    for (const row of rows) {{
      const div = document.createElement('div');
      div.className = 'row';
      const q = document.createElement('div');
      q.className = 'q';
      q.textContent = row.input ?? row.prompt ?? JSON.stringify(row);
      const a = document.createElement('div');
      a.textContent = row.output ?? row.reply ?? '';
      div.appendChild(q);
      div.appendChild(a);
      root.appendChild(div);
    }}
  }});
</script>
</body>
</html>
"""


def _load_public_examples(dataset_dir: Path, limit: int) -> list[dict[str, Any]]:
    examples: list[dict[str, Any]] = []
    for path in sorted(dataset_dir.rglob("*")):
        if len(examples) >= limit:
            break
        if path.is_symlink() or not path.is_file():
            continue
        if path.suffix.lower() not in {".jsonl", ".json"}:
            continue
        try:
            text = path.read_text()
        except (OSError, UnicodeDecodeError):
            continue
        if path.suffix.lower() == ".jsonl":
            for line in text.splitlines():
                if len(examples) >= limit:
                    break
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(row, dict):
                    examples.append(row)
        else:
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict):
                parsed = parsed.get("examples", [])
            if isinstance(parsed, list):
                for row in parsed:
                    if len(examples) >= limit:
                        break
                    if isinstance(row, dict):
                        examples.append(row)
    return examples


def _guard_private_content(pkg: Path, project: ProjectConfig) -> None:
    needles = [str(project.root), str(core_config.REPO_ROOT), *PRIVATE_CONTENT_MARKERS]
    for path in sorted(pkg.rglob("*")):
        if not path.is_file() or path.is_symlink():
            continue
        if path.suffix.lower() not in TEXT_FILE_SUFFIXES:
            continue
        text = path.read_text(errors="replace")
        for needle in needles:
            if needle and needle in text:
                raise PublishPrivacyError(
                    f"refusing to publish {path.relative_to(pkg)}: contains private marker {needle!r}"
                )


def prepare_package(
    project: ProjectConfig,
    run_id: str,
    *,
    kind: str = "model",
    public_dataset: Path | str | None = None,
) -> Path:
    """Stage a fresh, privacy-checked publication package locally. No network access."""
    if kind not in REPO_TYPES:
        raise ValueError(f"Unknown package kind '{kind}'. Expected one of: {', '.join(REPO_TYPES)}")
    run_dir = project.resolve_run_dir(run_id)
    meta = json.loads((run_dir / "run.json").read_text())
    if meta.get("run_id") != run_id:
        raise ValueError(f"run.json in {run_dir} does not match requested run '{run_id}'")

    if kind in {"dataset", "space"} and public_dataset is None:
        raise ValueError(
            f"kind='{kind}' requires public_dataset: pass the explicitly selected shareable data directory."
        )

    pkg = _fresh_stage_dir(project, kind, run_id)

    if kind == "model":
        fused_dir = _require_fused_dir(meta, run_id)
        if fused_dir.is_symlink():
            raise PublishPrivacyError("refusing symlinked export")
        for src in fused_dir.iterdir():
            if src.is_symlink() or not src.is_file():
                continue
            if (src.name in MODEL_FILES or src.name == "model.safetensors"
                    or src.match("model-?????-of-?????.safetensors") or src.suffix == ".gguf"):
                shutil.copy2(src, pkg / src.name)

        benchmark_src = run_dir / "eval-reports" / "benchmark.png"
        has_benchmark = (
            benchmark_src.is_file() and not benchmark_src.is_symlink()
            and _sanitize_png(benchmark_src, pkg / "benchmark.png")
        )

        dataset_staged = False
        if public_dataset is not None:
            _stage_public_dataset(Path(public_dataset), pkg / "dataset")
            dataset_staged = True

        card = _model_card(
            project=project,
            meta=meta,
            quant=_quantization_info(project, fused_dir),
            metrics=_measured_scalar_metrics(run_id),
            counts=_dataset_counts(meta),
            training=_training_settings(run_dir),
            has_benchmark=has_benchmark,
            dataset_staged=dataset_staged,
        )
        (pkg / "README.md").write_text(card)

    elif kind == "dataset":
        counts = _stage_public_dataset(Path(public_dataset), pkg)
        listing = "\n".join(f"- `{name}`: {count} rows" for name, count in sorted(counts.items()))
        (pkg / "README.md").write_text(
            f"""---
license: {_field(project.publish_cfg.get('license'))}
---

# {project.name} public dataset

An explicitly selected, shareable subset of the project '{project.name}' dataset.
This is curated public data, not the raw training corpus.

## Files
{listing or '- unknown'}

## Limitations
{_field(project.publish_cfg.get('limitations'))}

## License & attribution
{_field(project.publish_cfg.get('license'))}
"""
        )

    else:  # kind == "space"
        model_alias = _field(meta.get("model_alias"))
        examples = _load_public_examples(Path(public_dataset), MAX_SPACE_EXAMPLES)
        payload = json.dumps(examples, ensure_ascii=False).replace("</", "<\\/")
        (pkg / "examples.json").write_text(payload)
        (pkg / "index.html").write_text(_space_index_html(project, model_alias))
        (pkg / "README.md").write_text(
            f"""---
title: {project.name} demo
sdk: static
app_file: index.html
pinned: false
---

# {project.name} interactive demo

Static Space rendering {len(examples)} public example(s). No model weights are shipped here.
"""
        )

    _guard_private_content(pkg, project)
    return pkg


def publish_package(
    local_dir: Path | str,
    *,
    repo_id: str,
    repo_type: str = "model",
    private: bool = True,
    commit_message: str | None = None,
    api: Any = None,
) -> str:
    """Upload a prepared package to HF Hub. Private by default; all callers are explicit."""
    if repo_type not in REPO_TYPES:
        raise ValueError(f"repo_type must be one of {REPO_TYPES}, got '{repo_type}'")
    if not repo_id or not repo_id.strip():
        raise ValueError("repo_id must be a non-empty Hugging Face repository id")
    local_dir = Path(local_dir)
    if local_dir.is_symlink():
        raise PublishPrivacyError("refusing symlinked package")
    if not local_dir.is_dir():
        raise FileNotFoundError(f"Package directory not found: {local_dir}")
    for path in local_dir.rglob("*"):
        if path.is_symlink():
            raise PublishPrivacyError(f"refusing to upload symlink: {path}")

    api = api if api is not None else _create_hf_api()
    api.create_repo(repo_id=repo_id, repo_type=repo_type, private=bool(private), exist_ok=True)
    message = commit_message or f"Upload prepared {repo_type} package: {repo_id}"
    url = api.upload_folder(
        folder_path=str(local_dir),
        repo_id=repo_id,
        repo_type=repo_type,
        commit_message=message,
    )
    return str(url)


def publish_model(
    project: ProjectConfig,
    run_id: str,
    *,
    repo_id_override: str | None = None,
    private: bool | None = None,
) -> str:
    """Stage a privacy-checked package for a fused run and upload it to HF Hub."""
    run_dir = project.resolve_run_dir(run_id)
    meta = json.loads((run_dir / "run.json").read_text())
    _require_fused_dir(meta, run_id)

    repo_id = repo_id_override or project.publish_cfg.get("hf_repo_template", "").format(
        project=project.name,
        model=meta["model_alias"],
        run_id=meta["run_id"],
    )
    if not repo_id:
        raise ValueError(
            "No publish destination configured. Set publish.hf_repo_template in project.yaml or pass --repo-id."
        )
    is_private = bool(project.publish_cfg.get("private", True)) if private is None else private

    pkg = prepare_package(project, run_id, kind="model")
    url = publish_package(
        pkg,
        repo_id=repo_id,
        repo_type="model",
        private=is_private,
        api=_create_hf_api(),
    )
    print(f"[publish] uploaded {pkg} -> {repo_id} ({url})")
    return url