"""BF16 LoRA training runner wrapping mlx_lm.lora with reproducible run state.

Beyond launching `mlx_lm.lora`, this runner records:
  - an input/config/prompt fingerprint plus a ``core.manifests`` run manifest
    (training data hashes, resolved config, prompt files, git revision,
    hardware, package versions and seed);
  - an atomically written ``run.json`` whose ``status`` moves through
    ``running`` -> ``success``/``failed`` (``dry_run`` for preflights). A run
    is only ``success`` when the training process saved an adapter;
  - ``telemetry.json`` parsed from the live training log: measured validation
    losses, throughput, peak memory, wall time and ETA, plus validation-based
    selection of the best saved checkpoint and optional patience-based early
    stopping;
  - guarded checkpoint resume via ``resume_from=<run id>``: resuming is
    refused when any hashed training input or the resolved config changed.
"""

from __future__ import annotations

import importlib.metadata
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from core.config import REPO_ROOT, ProjectConfig, load_preset
from core.hardware import detect_hardware
from core.manifests import sha256_file, stable_id, write_manifest

# Adapter filenames produced by mlx_lm.lora (tuner.trainer): periodic
# checkpoints are f"{iteration:07d}_adapters.safetensors", the final adapter
# is "adapters.safetensors" in the --adapter-path directory.
FINAL_ADAPTER_FILENAME = "adapters.safetensors"
_CHECKPOINT_GLOB = "*_adapters.safetensors"

# Config keys excluded from the resume fingerprint: they describe where this
# run writes or where this run's snapshot lives, not what it trains on, so
# they legitimately differ between run directories (the snapshot content is
# hashed directly as train_jsonl/valid_jsonl, and prompt hashes cover the rest).
_VOLATILE_CONFIG_KEYS = ("adapter_path", "resume_adapter_file", "data")

# mlx_lm 0.32.x plain (non-TTY rich) log lines:
#   "    50    val  2.900    0.40s"
#   "    50    2.800 ▼      520      5.0k"
#   "save  0000050_adapters.safetensors"
# plus the peak-memory line emitted by core.train.lora_entry after training.
# The "Iter N: Val loss ..." / "Train loss ..." patterns cover pre-0.30 logs.
_VAL_LINE_RE = re.compile(r"^\s*(\d+)\s+val\s+(\d+(?:\.\d+)?)\s+(\d+(?:\.\d+)?)s")
_TRAIN_LINE_RE = re.compile(r"^\s*(\d+)\s+(\d+(?:\.\d+)?)\s*(?:[▼▲]\s+)?([\d,]+)\s+(\d+(?:\.\d+)?)k")
_SAVE_LINE_RE = re.compile(r"save\s+(\d{7})_adapters\.safetensors")
_PEAK_MEMORY_RE = re.compile(r"Peak memory:\s*(\d+(?:\.\d+)?)\s*GB")
_LEGACY_VAL_LINE_RE = re.compile(r"Iter\s+(\d+):.*?[Vv]al loss\s+(\d+(?:\.\d+)?)")
_LEGACY_TRAIN_LINE_RE = re.compile(
    r"Iter\s+(\d+): Train loss\s+(\d+(?:\.\d+)?).*?[Tt]okens per second:\s*(\d+(?:\.\d+)?)", re.DOTALL
)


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


def _package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def _versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "mlx": _package_version("mlx"),
        "mlx-lm": _package_version("mlx-lm"),
    }


def _write_json_atomic(path: Path, doc: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(doc, fh, indent=2)
            fh.write("\n")
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _ensure_nonempty(path: Path) -> None:
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                return
    raise ValueError(f"Processed split is empty: {path}. At least one record is required.")


def _prompt_files(project: ProjectConfig) -> dict[str, Path]:
    """Prompt files that shape training data, by manifest-relative name."""
    dataset_cfg = project.raw.get("dataset") or {}
    prompts: dict[str, Path] = {}
    for key in ("student_system_prompt", "teacher_system_prompt"):
        rel = dataset_cfg.get(key)
        if not rel:
            continue
        path = project.resolve_path(rel)
        if path.is_file():
            prompts[f"prompts/{Path(rel).name}"] = path
    return prompts


def _fingerprint_view(
    lora_cfg: dict[str, Any], prompts: dict[str, Path], train_path: Path, valid_path: Path
) -> dict[str, Any]:
    config_view = {k: v for k, v in lora_cfg.items() if k not in _VOLATILE_CONFIG_KEYS}
    return {
        "train_jsonl": sha256_file(train_path),
        "valid_jsonl": sha256_file(valid_path),
        "lora_config": stable_id(config_view),
        "prompts": {name: sha256_file(p) for name, p in sorted(prompts.items())},
    }


def _verify_snapshot_matches(source: Path, snapshot: Path) -> bool:
    """Raise when a copied run input differs from the file being trained on."""
    if source.is_file() != snapshot.is_file():
        raise ValueError(f"Run input snapshot mismatch: {source} vs {snapshot}")
    if not source.is_file():
        return True
    if sha256_file(source) != sha256_file(snapshot):
        raise ValueError(
            f"Run input snapshot does not match the trained file: {snapshot} != {source}"
        )
    return True


def _training_fingerprint(
    train_path: Path, valid_path: Path, lora_cfg: dict[str, Any], prompts: dict[str, Path]
) -> dict[str, Any]:
    return _fingerprint_view(lora_cfg, prompts, train_path, valid_path)


def _latest_saved_checkpoint(adapter_dir: Path) -> Path | None:
    checkpoints = list(adapter_dir.glob(_CHECKPOINT_GLOB))
    if not checkpoints:
        return None
    return max(checkpoints, key=lambda p: int(p.stem.split("_")[0]))


def _resolve_resume_adapter(project: ProjectConfig, resume_from: str) -> Path:
    prior_dir = project.resolve_run_dir(resume_from)
    adapter = _latest_saved_checkpoint(prior_dir / "adapters")
    if adapter is None:
        adapter = prior_dir / "adapters" / FINAL_ADAPTER_FILENAME
    if not adapter.is_file():
        raise FileNotFoundError(f"Run '{resume_from}' has no saved adapter to resume from: {prior_dir}")
    return adapter


def select_best_checkpoint(
    val_history: list[dict[str, Any]],
    checkpoints: list[dict[str, Any]],
    *,
    total_iters: int | None,
    final_adapter_present: bool,
) -> dict[str, Any] | None:
    """Pick the saved checkpoint with the lowest measured validation loss.

    Only checkpoints whose iteration has a matching validation report are
    candidates. The final adapter is a candidate when the last validation ran
    at ``total_iters`` and no periodic checkpoint covers that iteration.
    Ties resolve to the earlier iteration. Returns None when nothing matches.
    """
    val_by_iter = {v["iteration"]: v["val_loss"] for v in val_history}
    candidates: list[tuple[float, int, str]] = []
    checkpoint_iters = set()
    for cp in checkpoints:
        checkpoint_iters.add(cp["iteration"])
        loss = val_by_iter.get(cp["iteration"])
        if loss is not None:
            candidates.append((loss, cp["iteration"], cp["filename"]))
    final_loss = val_by_iter.get(total_iters) if total_iters is not None else None
    if final_adapter_present and final_loss is not None and total_iters not in checkpoint_iters:
        candidates.append((final_loss, int(total_iters), FINAL_ADAPTER_FILENAME))
    if not candidates:
        return None
    loss, iteration, name = min(candidates, key=lambda c: (c[0], c[1]))
    return {"iteration": iteration, "checkpoint": name, "val_loss": loss}


def strip_log_colors(text: str) -> str:
    return re.sub(r"\x1b\[[0-9;]*m", "", text)


class TrainLogTelemetry:
    """Incremental parser for mlx_lm.lora training output.

    ``feed`` accepts one log line with an optional wall-clock timestamp
    (defaults to ``time.time()``). It tracks validation losses, training
    reports (throughput), saved checkpoints, peak memory and an ETA estimate
    derived from the rate between the first and latest training reports.
    ``stagnation`` counts consecutive validation reports without improvement
    over the best loss seen so far, which drives early stopping.
    """

    def __init__(self, *, total_iters: int | None = None):
        self.total_iters = total_iters
        self.val_history: list[dict[str, Any]] = []
        self.train_reports: list[dict[str, Any]] = []
        self.checkpoints: list[dict[str, Any]] = []
        self.peak_memory_gb: float | None = None
        self.eta_seconds: float | None = None
        self.stagnation = 0
        self._best_val: float | None = None
        self._first_report: tuple[float, int] | None = None

    def feed(self, line: str, *, timestamp: float | None = None) -> None:
        ts = time.time() if timestamp is None else timestamp
        line = strip_log_colors(line)
        m = _PEAK_MEMORY_RE.search(line)
        if m:
            self.peak_memory_gb = float(m.group(1))

        m = _SAVE_LINE_RE.search(line)
        if m:
            iteration = int(m.group(1))
            if all(c["iteration"] != iteration for c in self.checkpoints):
                self.checkpoints.append({"iteration": iteration, "filename": m.group(0).split()[-1]})
            return

        m = _VAL_LINE_RE.match(line)
        if m:
            self._record_val(int(m.group(1)), float(m.group(2)), float(m.group(3)))
            return
        m = _LEGACY_VAL_LINE_RE.search(line)
        if m:
            self._record_val(int(m.group(1)), float(m.group(2)), None)
            return

        m = _TRAIN_LINE_RE.match(line)
        if m:
            self._record_train(
                int(m.group(1)), float(m.group(2)), float(m.group(3).replace(",", "")), ts
            )
            return
        m = _LEGACY_TRAIN_LINE_RE.search(line)
        if m:
            self._record_train(int(m.group(1)), float(m.group(2)), float(m.group(3)), ts)

    def _record_val(self, iteration: int, val_loss: float, val_time: float | None) -> None:
        self.val_history.append(
            {"iteration": iteration, "val_loss": val_loss, "val_time": val_time}
        )
        if self._best_val is None or val_loss < self._best_val:
            self._best_val = val_loss
            self.stagnation = 0
        else:
            self.stagnation += 1

    def _record_train(self, iteration: int, train_loss: float, tokens_per_second: float, ts: float) -> None:
        self.train_reports.append(
            {
                "iteration": iteration,
                "train_loss": train_loss,
                "tokens_per_second": tokens_per_second,
            }
        )
        if self._first_report is None:
            self._first_report = (ts, iteration)
            return
        t0, it0 = self._first_report
        dt = ts - t0
        if dt > 0 and iteration > it0 and self.total_iters:
            rate = (iteration - it0) / dt
            self.eta_seconds = max(0.0, (self.total_iters - iteration) / rate)

    def should_stop_early(self, patience: int) -> bool:
        """True when validation has failed to improve for ``patience``
        consecutive evaluations and at least one checkpoint is saved (stopping
        before the first save would leave nothing to recover)."""
        if not self.val_history or not self.checkpoints:
            return False
        return self.stagnation >= patience


def run_lora_train(
    project: ProjectConfig,
    model_alias: str,
    *,
    preset_override: str | None = None,
    dry_run: bool = False,
    resume_from: str | None = None,
    seed: int | None = None,
    patience: int | None = None,
) -> Path:
    """Launch BF16 LoRA fine-tuning via `mlx_lm.lora` and save run metadata.

    Args:
        project: Target project.
        model_alias: Model alias from project.yaml.
        preset_override: Preset name or yaml path replacing the model's preset.
        dry_run: Write run state (run.json status ``dry_run``, config, manifest)
            without launching training.
        resume_from: Run id whose latest saved checkpoint resumes training.
            Refused when hashed training inputs or the resolved config changed.
        seed: PRNG seed overriding the preset's ``seed``.
        patience: Stop training after this many consecutive validation reports
            without improvement, but only once a checkpoint has been saved.
    """
    spec = project.model_spec(model_alias)
    base_model = spec["base_model"]
    preset_name = preset_override or spec.get("preset", "lora_1.7b_bf16")
    preset = load_preset(preset_name)

    if seed is not None and not isinstance(seed, int):
        raise ValueError(f"seed must be an integer or None, got {seed!r}")
    if patience is not None and (not isinstance(patience, int) or patience < 1):
        raise ValueError(f"patience must be an integer >= 1 or None, got {patience!r}")

    data_dir = project.data_dir / "processed"
    train_path = data_dir / "train.jsonl"
    valid_path = data_dir / "valid.jsonl"
    if not train_path.exists() or not valid_path.exists():
        raise FileNotFoundError(
            f"Processed dataset missing in {data_dir}. Run `make filter PROJECT={project.name}` first."
        )
    if not dry_run:
        _ensure_nonempty(train_path)
        _ensure_nonempty(valid_path)

    # Unique run directory: timestamps have second resolution, so repeated runs
    # of the same project/alias within one second get a numeric suffix.
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    run_dir = project.runs_dir / f"{stamp}-{project.name}-{model_alias}"
    suffix = 2
    while run_dir.exists():
        run_dir = project.runs_dir / f"{stamp}-{project.name}-{model_alias}-{suffix}"
        suffix += 1
    run_id = run_dir.name

    # Training reads the run-local immutable snapshot of the processed splits,
    # never the live data dir (which `make filter` may rewrite mid-run). The
    # "data" path is run-specific and therefore excluded from the resume
    # fingerprint; its content is hashed directly.
    snapshot_inputs_dir = run_dir / "inputs"
    lora_cfg: dict[str, Any] = {
        **preset,
        "model": base_model,
        "train": True,
        "data": str(snapshot_inputs_dir),
    }
    if seed is not None:
        lora_cfg["seed"] = seed
    if "train_overrides" in spec:
        lora_cfg.update(spec["train_overrides"])

    prompts = _prompt_files(project)
    fingerprint = _training_fingerprint(train_path, valid_path, lora_cfg, prompts)

    resumed_from: str | None = None
    if resume_from is not None:
        prior_meta_path = project.resolve_run_dir(resume_from) / "run.json"
        try:
            prior_meta = json.loads(prior_meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError(f"Cannot resume from unreadable run.json: {prior_meta_path}") from exc
        prior_fingerprint = prior_meta.get("fingerprint")
        if not isinstance(prior_fingerprint, dict) or prior_fingerprint != fingerprint:
            raise ValueError(
                f"Refusing to resume run '{resume_from}': training inputs or resolved "
                f"configuration changed since that run recorded in {prior_meta_path}"
            )
        lora_cfg["resume_adapter_file"] = str(_resolve_resume_adapter(project, resume_from))
        resumed_from = resume_from

    run_dir.mkdir(parents=True, exist_ok=True)
    adapter_dir = run_dir / "adapters"
    adapter_dir.mkdir()
    lora_cfg["adapter_path"] = str(adapter_dir)
    cfg_path = run_dir / "lora_config.yaml"
    cfg_path.write_text(yaml.safe_dump(lora_cfg, sort_keys=False))

    # Snapshot the exact training inputs next to the manifest so checksums
    # stay valid and the run manifest stays relocatable (verify_manifest
    # resolves entries relative to the manifest directory).
    inputs_dir = snapshot_inputs_dir
    inputs_dir.mkdir(parents=True)
    manifest_files = ["lora_config.yaml", "inputs/train.jsonl", "inputs/valid.jsonl"]
    snapshot_sources = [(train_path, inputs_dir / "train.jsonl"), (valid_path, inputs_dir / "valid.jsonl")]
    for name, src in prompts.items():
        dst = inputs_dir / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        snapshot_sources.append((src, dst))
        manifest_files.append(f"inputs/{name}")
    for src, dst in snapshot_sources:
        shutil.copy2(src, dst)
        _verify_snapshot_matches(src, dst)

    write_manifest(
        run_dir / "manifest.json",
        "run",
        metadata={
            "run_id": run_id,
            "project": project.name,
            "model_alias": model_alias,
            "base_model": base_model,
            "preset": preset_name,
            "git_sha": _git_sha(),
            "hardware": detect_hardware(),
            "versions": _versions(),
            "seed": lora_cfg.get("seed"),
            "fingerprint": fingerprint,
            "resumed_from": resumed_from,
        },
        files=manifest_files,
    )

    chat_template_args = spec.get("chat_template_args") or project.raw.get("train", {}).get("chat_template_args")
    meta: dict[str, Any] = {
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
        "manifest": "manifest.json",
        "seed": lora_cfg.get("seed"),
        "fingerprint": fingerprint,
        "resumed_from": resumed_from,
        "dry_run": dry_run,
        "status": "running",
        "outputs": [],
    }
    if chat_template_args:
        meta["chat_template_args"] = chat_template_args

    if dry_run:
        meta["status"] = "dry_run"
        _write_json_atomic(run_dir / "run.json", meta)
        print(f"[train] run_id={run_id} (dry run)")
        return run_dir

    _write_json_atomic(run_dir / "run.json", meta)

    # Always launch through the wrapper so chat-template defaults and the
    # post-training peak-memory telemetry line are applied consistently.
    cmd = [
        sys.executable,
        "-m",
        "core.train.lora_entry",
        "--chat-template-args",
        json.dumps(chat_template_args or {}),
        "--",
        "--config",
        str(cfg_path),
    ]
    print(f"[train] run_id={run_id}")
    print(f"[train] cmd: {' '.join(cmd)}")

    telemetry = TrainLogTelemetry(total_iters=lora_cfg.get("iters"))
    early_stopped = False
    started = time.monotonic()
    train_log = run_dir / "train.log"
    with train_log.open("w", encoding="utf-8") as lf:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            lf.write(line)
            lf.flush()
            telemetry.feed(line)
            if (
                not early_stopped
                and patience is not None
                and telemetry.should_stop_early(patience)
            ):
                early_stopped = True
                print(
                    f"[train] early stopping after {telemetry.stagnation} evaluations "
                    f"without validation improvement (patience={patience})"
                )
                proc.terminate()
        rc = proc.wait()
    duration = time.monotonic() - started

    final_adapter = adapter_dir / FINAL_ADAPTER_FILENAME
    final_adapter_present = final_adapter.is_file()
    saved_checkpoints = [
        c for c in telemetry.checkpoints if (adapter_dir / c["filename"]).is_file()
    ]
    if early_stopped:
        ok = bool(saved_checkpoints)
    elif rc != 0:
        ok = False
    else:
        ok = final_adapter_present

    best = select_best_checkpoint(
        telemetry.val_history,
        saved_checkpoints,
        total_iters=lora_cfg.get("iters"),
        final_adapter_present=final_adapter_present and not early_stopped,
    )
    best_rel = f"adapters/{best['checkpoint']}" if best else None
    # Stage the best checkpoint under the canonical adapters.safetensors name so
    # downstream fusion always reads the best weights from that fixed path,
    # while telemetry/outputs keep provenance and the latest periodic
    # checkpoint stays on disk for resume.
    if best and best["checkpoint"] != FINAL_ADAPTER_FILENAME:
        shutil.copy2(run_dir / best_rel, final_adapter)

    throughput_rates = [r["tokens_per_second"] for r in telemetry.train_reports]
    telemetry_doc = {
        "run_id": run_id,
        "project": project.name,
        "model_alias": model_alias,
        "total_iterations": lora_cfg.get("iters"),
        "steps_per_report": lora_cfg.get("steps_per_report"),
        "steps_per_eval": lora_cfg.get("steps_per_eval"),
        "validation_history": telemetry.val_history,
        "train_reports": telemetry.train_reports,
        "checkpoints": saved_checkpoints,
        "best_checkpoint": (
            {"iteration": best["iteration"], "path": best_rel, "val_loss": best["val_loss"]}
            if best
            else None
        ),
        "throughput": {
            "tokens_per_second_last": throughput_rates[-1] if throughput_rates else None,
            "tokens_per_second_mean": (
                sum(throughput_rates) / len(throughput_rates) if throughput_rates else None
            ),
        },
        "peak_memory_gb": telemetry.peak_memory_gb,
        "eta_seconds_last_estimate": telemetry.eta_seconds,
        "duration_seconds": duration,
        "early_stopped": early_stopped,
        "early_stopping_patience": patience,
        "exit_code": None if early_stopped else rc,
    }
    _write_json_atomic(run_dir / "telemetry.json", telemetry_doc)

    if ok:
        outputs = ["lora_config.yaml", "manifest.json", "telemetry.json"]
        if best_rel and (run_dir / best_rel).is_file():
            outputs.append(best_rel)
        elif final_adapter_present:
            outputs.append(f"adapters/{FINAL_ADAPTER_FILENAME}")
        adapter_config = adapter_dir / "adapter_config.json"
        if adapter_config.is_file():
            outputs.append("adapters/adapter_config.json")
        meta["status"] = "success"
        meta["outputs"] = outputs
        meta["best_checkpoint"] = telemetry_doc["best_checkpoint"]
        meta["telemetry"] = "telemetry.json"
        _write_json_atomic(run_dir / "run.json", meta)
        return run_dir

    meta["status"] = "failed"
    meta["outputs"] = []
    meta["telemetry"] = "telemetry.json"
    if early_stopped:
        meta["error"] = "early stopped before any checkpoint was saved"
    elif rc != 0:
        meta["error"] = f"training process exited with code {rc}"
    else:
        meta["error"] = f"training completed without saving an adapter in {adapter_dir}"
    _write_json_atomic(run_dir / "run.json", meta)

    if early_stopped:
        raise RuntimeError(meta["error"])
    if rc != 0:
        raise subprocess.CalledProcessError(rc, cmd)
    raise FileNotFoundError(meta["error"])