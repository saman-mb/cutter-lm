"""Source-named tests for core.train.runner: reproducible run state, telemetry,
checkpoint recovery, validation-based checkpoint selection and guarded resume.

All subprocess execution is mocked; no real MLX training ever runs.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
import yaml

import core.config as config_mod
import core.train.runner as runner_mod
from core.config import ProjectConfig
from core.manifests import verify_manifest

# Faithful plain-text rendering of mlx_lm 0.32.x rich output when stdout is a
# pipe: val reports ("  <it>    val  <loss>    <t>s"), train reports
# ("  <it>    <loss> ▼      <tok/s>     <tokens>k"), saves and the peak-memory
# line emitted by core.train.lora_entry after mlx_lm.lora finishes.
_LOG_LINES = [
    "  Loading configuration file lora_config.yaml\n",
    "     1    val  3.500    0.50s\n",
    "    25    3.100 ▼      500      2.5k\n",
    "    50    val  2.900    0.40s\n",
    "    50    2.800 ▼      520      5.0k\n",
    "save  0000050_adapters.safetensors\n",
    "    75    val  2.700    0.40s\n",
    "    75    2.600 ▼      510      7.5k\n",
    "save  0000075_adapters.safetensors\n",
    "   100    val  2.800    0.35s\n",
    "   100    2.400 ▼      530     10.0k\n",
    "Peak memory: 12.345 GB\n",
]


def _make_project(monkeypatch, tmp_path: Path, name: str = "tproj") -> ProjectConfig:
    # Same isolation pattern as tests/test_manifests.py: patch the module-level
    # REPO_ROOT so artifacts/data/runs resolve under tmp_path.
    monkeypatch.setattr(config_mod, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(runner_mod, "detect_hardware", lambda: {"platform": "test"})

    root = tmp_path / "project"
    (root / "prompts").mkdir(parents=True)
    (root / "prompts" / "student_system.txt").write_text("be brief\n")
    (root / "project.yaml").write_text(f"name: {name}\n")
    raw = {"dataset": {"student_system_prompt": "prompts/student_system.txt"}}
    models = {"m1": {"base_model": "Test/model-1b", "preset": "lora_1.7b_bf16"}}
    project = ProjectConfig(name=name, root=root, raw=raw, models=models)

    processed = project.data_dir / "processed"
    processed.mkdir(parents=True)
    (processed / "train.jsonl").write_text(json.dumps({"id": "t1"}) + "\n")
    (processed / "valid.jsonl").write_text(json.dumps({"id": "v1"}) + "\n")
    return project


class _FakeProc:
    def __init__(self, lines: list[str], rc: int = 0):
        self.stdout = iter(lines)
        self._rc = rc
        self.terminated = False
        self.returncode: int | None = None

    def terminate(self) -> None:
        self.terminated = True

    def wait(self) -> int:
        self.returncode = -15 if self.terminated else self._rc
        return self.returncode


def _fake_popen(
    monkeypatch,
    log_lines: list[str],
    rc: int = 0,
    *,
    write_adapters: bool | str = True,
):
    """Patch runner's subprocess.Popen with a factory that materializes the
    adapter files mlx_lm would have saved, derived from the --config path.

    ``write_adapters``: True -> final adapter plus periodic checkpoints,
    "final" -> only the final adapter, False -> nothing.
    """
    made: dict = {}

    def factory(cmd, **kwargs):
        cfg = Path(cmd[cmd.index("--config") + 1])
        run_dir = cfg.parent
        adapter_dir = run_dir / "adapters"
        adapter_dir.mkdir(parents=True, exist_ok=True)
        if write_adapters in (True, "final"):
            (adapter_dir / "adapters.safetensors").write_bytes(b"final")
            (adapter_dir / "adapter_config.json").write_text("{}")
        if write_adapters is True:
            (adapter_dir / "0000050_adapters.safetensors").write_bytes(b"cp50")
            (adapter_dir / "0000075_adapters.safetensors").write_bytes(b"cp75")
        proc = _FakeProc(log_lines, rc=rc)
        made["proc"] = proc
        made["run_dir"] = run_dir
        made["cmd"] = cmd
        return proc

    monkeypatch.setattr(runner_mod.subprocess, "Popen", factory)
    return made


def _run_jsons(project: ProjectConfig) -> list[dict]:
    docs = []
    for run_dir in sorted(project.runs_dir.iterdir()):
        meta_path = run_dir / "run.json"
        if meta_path.exists():
            docs.append(json.loads(meta_path.read_text()))
    return docs


def _only_run_json(project: ProjectConfig) -> dict:
    docs = _run_jsons(project)
    assert len(docs) == 1
    return docs[0]


# ---------------------------------------------------------------------------
# Log parsing / telemetry primitives
# ---------------------------------------------------------------------------


def test_colored_mlx_telemetry(tmp_path):
    from core.registry.dashboard import _parse_train_log

    line = "  \x1b[38;5;244m40\x1b[0m  \x1b[1;35mval\x1b[0m  \x1b[1m0.864\x1b[0m  0.07s"
    telemetry = runner_mod.TrainLogTelemetry()
    telemetry.feed(line)
    assert telemetry.val_history[0]["val_loss"] == 0.864
    log = tmp_path / "train.log"
    log.write_text(line)
    assert _parse_train_log(log)["val"] == [{"step": 40, "loss": 0.864}]


def test_train_log_telemetry_parses_val_train_save_and_peak_lines():
    t = runner_mod.TrainLogTelemetry(total_iters=100)
    for i, line in enumerate(_LOG_LINES):
        t.feed(line, timestamp=1000.0 + i)

    assert [(v["iteration"], v["val_loss"]) for v in t.val_history] == [
        (1, 3.5),
        (50, 2.9),
        (75, 2.7),
        (100, 2.8),
    ]
    assert [(r["iteration"], r["tokens_per_second"]) for r in t.train_reports] == [
        (25, 500.0),
        (50, 520.0),
        (75, 510.0),
        (100, 530.0),
    ]
    assert [c["iteration"] for c in t.checkpoints] == [50, 75]
    assert t.peak_memory_gb == pytest.approx(12.345)


def test_train_log_telemetry_parses_legacy_mlx_log_format():
    t = runner_mod.TrainLogTelemetry(total_iters=200)
    t.feed("Iter 100: Val loss 2.500, Val taken token accuracy 0.545\n", timestamp=1.0)
    t.feed(
        "Iter 100: Train loss 2.471, Learning Rate 0.000150, "
        "Tokens per second: 512.345, Trained tokens: 2560\n",
        timestamp=2.0,
    )
    assert t.val_history == [{"iteration": 100, "val_loss": 2.5, "val_time": None}]
    assert t.train_reports[-1]["tokens_per_second"] == pytest.approx(512.345)


def test_train_log_telemetry_eta_from_iteration_progress():
    t = runner_mod.TrainLogTelemetry(total_iters=100)
    # train reports at it=25 (t=1002) and it=50 (t=1004) -> 12.5 it/s, ETA 4s.
    t.feed("    25    3.100 ▼      500      2.5k\n", timestamp=1002.0)
    assert t.eta_seconds is None
    t.feed("    50    2.800 ▼      520      5.0k\n", timestamp=1004.0)
    assert t.eta_seconds == pytest.approx(4.0)


def test_select_best_checkpoint_prefers_lowest_validation_loss():
    val_history = [
        {"iteration": 50, "val_loss": 2.9},
        {"iteration": 75, "val_loss": 2.7},
        {"iteration": 100, "val_loss": 2.8},
    ]
    checkpoints = [
        {"iteration": 50, "filename": "0000050_adapters.safetensors"},
        {"iteration": 75, "filename": "0000075_adapters.safetensors"},
    ]
    best = runner_mod.select_best_checkpoint(
        val_history, checkpoints, total_iters=100, final_adapter_present=True
    )
    assert best == {"iteration": 75, "checkpoint": "0000075_adapters.safetensors", "val_loss": 2.7}


def test_select_best_checkpoint_matches_final_adapter_on_validation():
    val_history = [
        {"iteration": 50, "val_loss": 3.0},
        {"iteration": 100, "val_loss": 2.5},
    ]
    checkpoints = [{"iteration": 50, "filename": "0000050_adapters.safetensors"}]
    best = runner_mod.select_best_checkpoint(
        val_history, checkpoints, total_iters=100, final_adapter_present=True
    )
    assert best == {"iteration": 100, "checkpoint": "adapters.safetensors", "val_loss": 2.5}


def test_select_best_checkpoint_none_without_matching_validation():
    assert (
        runner_mod.select_best_checkpoint([], [], total_iters=100, final_adapter_present=True)
        is None
    )


# ---------------------------------------------------------------------------
# run_lora_train flows (mocked subprocess)
# ---------------------------------------------------------------------------


def test_dry_run_records_dry_run_status_and_reproducibility_manifest(
    monkeypatch, tmp_path: Path
):
    project = _make_project(monkeypatch, tmp_path)
    run_dir = runner_mod.run_lora_train(project, "m1", dry_run=True)

    meta = json.loads((run_dir / "run.json").read_text())
    assert meta["status"] == "dry_run"
    assert meta["outputs"] == []
    assert (run_dir / "lora_config.yaml").exists()
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["kind"] == "run"
    assert verify_manifest(run_dir / "manifest.json") is True
    assert manifest["metadata"]["fingerprint"] == meta["fingerprint"]
    assert manifest["metadata"]["hardware"] == {"platform": "test"}
    assert manifest["files"]["lora_config.yaml"]["sha256"]
    assert "inputs/train.jsonl" in manifest["files"]
    assert "inputs/valid.jsonl" in manifest["files"]
    assert "inputs/prompts/student_system.txt" in manifest["files"]
    # Snapshotted inputs match the dataset that was actually trained on.
    assert (run_dir / "inputs" / "train.jsonl").read_text() == (
        project.data_dir / "processed" / "train.jsonl"
    ).read_text()


def test_config_paths_are_isolated_in_run(monkeypatch, tmp_path: Path):
    """mlx_lm must train from the run-local snapshot, never the live data dir."""
    project = _make_project(monkeypatch, tmp_path)
    _fake_popen(monkeypatch, _LOG_LINES)
    run_dir = runner_mod.run_lora_train(project, "m1")

    cfg = yaml.safe_load((run_dir / "lora_config.yaml").read_text())
    data_dir = Path(cfg["data"])
    assert data_dir == run_dir / "inputs"
    assert Path(cfg["adapter_path"]) == run_dir / "adapters"
    assert (data_dir / "train.jsonl").is_file()
    assert (data_dir / "valid.jsonl").is_file()


def test_fingerprint_is_stable_across_run_directories(monkeypatch, tmp_path: Path):
    """The fingerprint must not embed run-dir-specific paths, or every resume
    would be refused because the resolved config legitimately differs per run."""
    project = _make_project(monkeypatch, tmp_path)
    _fake_popen(monkeypatch, _LOG_LINES)
    a = runner_mod.run_lora_train(project, "m1")
    _fake_popen(monkeypatch, _LOG_LINES)
    b = runner_mod.run_lora_train(project, "m1")

    fp_a = json.loads((a / "manifest.json").read_text())["metadata"]["fingerprint"]
    fp_b = json.loads((b / "manifest.json").read_text())["metadata"]["fingerprint"]
    assert fp_a == fp_b


def test_fingerprint_view_ignores_run_specific_data_path_but_not_training_config(tmp_path: Path):
    train_path = tmp_path / "train.jsonl"
    valid_path = tmp_path / "valid.jsonl"
    train_path.write_text(json.dumps({"id": "t1"}) + "\n")
    valid_path.write_text(json.dumps({"id": "v1"}) + "\n")
    base = {"model": "m", "iters": 10}

    def _view(**overrides) -> dict:
        cfg = {**base, "data": "/runA/inputs", **overrides}
        return runner_mod._fingerprint_view(cfg, {}, train_path, valid_path)

    # The data directory path is run-specific and must not enter the fingerprint.
    assert _view(data="/runB/inputs") == _view()
    # Real training settings must.
    assert _view(iters=99) != _view()
    assert _view(model="other") != _view()
    # The data contents themselves must.
    fp_before = _view()
    train_path.write_text(json.dumps({"id": "changed"}) + "\n")
    assert _view() != fp_before

    # resume_adapter_file stays volatile; the training config itself does not.
    assert _view(resume_adapter_file="/x/y") == _view()


def test_snapshot_input_mismatch_is_detected(tmp_path: Path):
    """Copied inputs must be verified against the files actually trained on."""
    src = tmp_path / "train.jsonl"
    dst = tmp_path / "train.copy.jsonl"

    assert runner_mod._verify_snapshot_matches(src, dst) is True

    src.write_text(json.dumps({"id": "t1"}) + "\n")
    dst.write_text(src.read_text())
    assert runner_mod._verify_snapshot_matches(src, dst) is True

    dst.write_text(json.dumps({"id": "tampered"}) + "\n")
    with pytest.raises(ValueError, match="snapshot"):
        runner_mod._verify_snapshot_matches(src, dst)


def test_real_run_success_records_telemetry_and_best_checkpoint(monkeypatch, tmp_path: Path):
    project = _make_project(monkeypatch, tmp_path)
    made = _fake_popen(monkeypatch, _LOG_LINES)

    run_dir = runner_mod.run_lora_train(project, "m1", seed=7)
    meta = _only_run_json(project)
    assert meta["status"] == "success"
    assert meta["seed"] == 7
    assert meta["resumed_from"] is None
    assert meta["best_checkpoint"] == {
        "iteration": 75,
        "path": "adapters/0000075_adapters.safetensors",
        "val_loss": 2.7,
    }
    for rel in meta["outputs"]:
        assert (run_dir / rel).is_file(), rel

    cfg = yaml.safe_load((run_dir / "lora_config.yaml").read_text())
    assert cfg["seed"] == 7  # explicit seed overrides the preset's 42
    assert cfg["train"] is True

    telemetry = json.loads((run_dir / "telemetry.json").read_text())
    assert telemetry["early_stopped"] is False
    assert telemetry["peak_memory_gb"] == pytest.approx(12.345)
    assert telemetry["throughput"]["tokens_per_second_last"] == pytest.approx(530.0)
    assert telemetry["throughput"]["tokens_per_second_mean"] == pytest.approx((500 + 520 + 510 + 530) / 4)
    assert len(telemetry["validation_history"]) == 4
    assert telemetry["duration_seconds"] >= 0.0
    assert made["run_dir"] == run_dir


def test_real_run_refuses_empty_processed_splits(monkeypatch, tmp_path: Path):
    project = _make_project(monkeypatch, tmp_path)
    made = _fake_popen(monkeypatch, _LOG_LINES)
    (project.data_dir / "processed" / "train.jsonl").write_text("\n  \n")

    with pytest.raises(ValueError, match="empty"):
        runner_mod.run_lora_train(project, "m1")
    assert not made  # training never launched


def test_dry_run_tolerates_existing_but_empty_splits(monkeypatch, tmp_path: Path):
    project = _make_project(monkeypatch, tmp_path)
    (project.data_dir / "processed" / "valid.jsonl").write_text("")
    run_dir = runner_mod.run_lora_train(project, "m1", dry_run=True)
    assert json.loads((run_dir / "run.json").read_text())["status"] == "dry_run"


def test_failed_process_marks_run_failed_and_raises(monkeypatch, tmp_path: Path):
    project = _make_project(monkeypatch, tmp_path)
    _fake_popen(monkeypatch, _LOG_LINES, rc=1, write_adapters=False)

    with pytest.raises(subprocess.CalledProcessError):
        runner_mod.run_lora_train(project, "m1")
    meta = _only_run_json(project)
    assert meta["status"] == "failed"
    assert meta["outputs"] == []


def test_success_without_adapter_file_marks_failed(monkeypatch, tmp_path: Path):
    project = _make_project(monkeypatch, tmp_path)
    _fake_popen(monkeypatch, _LOG_LINES, rc=0, write_adapters=False)

    with pytest.raises((RuntimeError, FileNotFoundError)):
        runner_mod.run_lora_train(project, "m1")
    meta = _only_run_json(project)
    assert meta["status"] == "failed"


def test_early_stopping_terminates_after_patience_evals(monkeypatch, tmp_path: Path):
    project = _make_project(monkeypatch, tmp_path)
    lines = [
        "     1    val  3.500    0.50s\n",
        "    50    val  2.900    0.40s\n",
        "save  0000050_adapters.safetensors\n",
        "    75    val  2.950    0.40s\n",
        "   100    val  3.000    0.35s\n",
        "   125    val  3.100    0.35s\n",  # never reached; runner terminates first
    ]
    made = _fake_popen(monkeypatch, lines)

    run_dir = runner_mod.run_lora_train(project, "m1", patience=2)
    meta = _only_run_json(project)
    assert meta["status"] == "success"  # early stop with a saved checkpoint is a success
    assert made["proc"].terminated is True
    telemetry = json.loads((run_dir / "telemetry.json").read_text())
    assert telemetry["early_stopped"] is True
    assert telemetry["best_checkpoint"]["iteration"] == 50
    assert meta["best_checkpoint"]["path"] == "adapters/0000050_adapters.safetensors"
    # Best validation checkpoint is staged as adapters.safetensors for fusion.
    assert (run_dir / "adapters" / "adapters.safetensors").read_bytes() == b"cp50"


def test_early_stopping_is_safe_without_saved_checkpoints(monkeypatch, tmp_path: Path):
    project = _make_project(monkeypatch, tmp_path)
    lines = [
        "     1    val  3.500    0.50s\n",
        "    50    val  2.900    0.40s\n",
        "    75    val  2.950    0.40s\n",
        "   100    val  3.000    0.35s\n",  # stagnation >= patience, but no save yet
        "   125    val  2.500    0.35s\n",
    ]
    made = _fake_popen(monkeypatch, lines, write_adapters="final")

    run_dir = runner_mod.run_lora_train(project, "m1", patience=2)
    assert made["proc"].terminated is False
    meta = _only_run_json(project)
    assert meta["status"] == "success"
    telemetry = json.loads((run_dir / "telemetry.json").read_text())
    assert telemetry["early_stopped"] is False


def test_resume_refuses_when_inputs_changed(monkeypatch, tmp_path: Path):
    project = _make_project(monkeypatch, tmp_path)
    _fake_popen(monkeypatch, _LOG_LINES)
    first = runner_mod.run_lora_train(project, "m1")
    first_id = json.loads((first / "run.json").read_text())["run_id"]

    (project.data_dir / "processed" / "train.jsonl").write_text(json.dumps({"id": "changed"}) + "\n")
    made = _fake_popen(monkeypatch, _LOG_LINES)

    with pytest.raises(ValueError, match="[Rr]esume"):
        runner_mod.run_lora_train(project, "m1", resume_from=first_id)
    assert not made  # refused before launching training


def test_resume_uses_latest_saved_checkpoint_and_records_lineage(monkeypatch, tmp_path: Path):
    project = _make_project(monkeypatch, tmp_path)
    _fake_popen(monkeypatch, _LOG_LINES)
    first = runner_mod.run_lora_train(project, "m1")
    first_meta = json.loads((first / "run.json").read_text())
    first_id = first_meta["run_id"]

    made = _fake_popen(monkeypatch, _LOG_LINES)
    second = runner_mod.run_lora_train(project, "m1", resume_from=first_id)
    second_meta = json.loads((second / "run.json").read_text())

    assert second_meta["resumed_from"] == first_id
    cfg = yaml.safe_load((second / "lora_config.yaml").read_text())
    # Latest checkpoint of the resumed run wins over the final adapter.
    assert cfg["resume_adapter_file"] == str(first / "adapters" / "0000075_adapters.safetensors")
    manifest = json.loads((second / "manifest.json").read_text())
    assert manifest["metadata"]["resumed_from"] == first_id
    assert made["run_dir"] == second
    # Staging the best checkpoint must not clobber the latest periodic
    # checkpoint, so resume keeps finding the same file.
    assert (first / "adapters" / "0000075_adapters.safetensors").read_bytes() == b"cp75"
    assert (first / "adapters" / "adapters.safetensors").read_bytes() == b"cp75"


def test_run_ids_stay_unique_within_the_same_second(monkeypatch, tmp_path: Path):
    project = _make_project(monkeypatch, tmp_path)
    _fake_popen(monkeypatch, _LOG_LINES)
    a = runner_mod.run_lora_train(project, "m1")
    _fake_popen(monkeypatch, _LOG_LINES)
    b = runner_mod.run_lora_train(project, "m1")
    assert a != b