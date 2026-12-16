from __future__ import annotations

import json
import platform
import sys
from pathlib import Path

import pytest

from core.config import ProjectConfig
from core import hardware


def _fake_inventory(**overrides):
    base = {
        "platform": "darwin",
        "processor": "arm64",
        "cpu_count": 8,
        "ram_gb": 32.0,
        "disk_free_gb": 500.0,
        "metal": True,
        "gpus": {"cuda": [], "rocm": []},
        "distributed": {"world_size": 1, "num_nodes": 1, "master_addr": None},
    }
    base.update(overrides)
    return base


# ---------------------------------------------------------------------------
# detect_hardware
# ---------------------------------------------------------------------------


def test_detect_hardware_returns_json_serializable_schema(monkeypatch):
    monkeypatch.setattr(hardware, "_detect_platform", lambda: "darwin")
    monkeypatch.setattr(hardware, "_detect_processor", lambda: "arm64")
    monkeypatch.setattr(hardware, "_detect_ram_gb", lambda: 32.0)
    monkeypatch.setattr(hardware, "_detect_disk_free_gb", lambda: 500.0)
    monkeypatch.setattr(hardware, "_detect_metal", lambda: True)
    monkeypatch.setattr(
        hardware, "_detect_cuda_gpus", lambda: [{"name": "NVIDIA H100", "memory_gb": 80.0}]
    )
    monkeypatch.setattr(hardware, "_detect_rocm_gpus", lambda: [])
    monkeypatch.setattr(hardware, "_detect_distributed_env", lambda: {"world_size": 1, "num_nodes": 1, "master_addr": None})

    info = hardware.detect_hardware()
    json.dumps(info)  # must be JSON-serializable

    assert info["platform"] == "darwin"
    assert info["processor"] == "arm64"
    assert info["ram_gb"] == 32.0
    assert info["disk_free_gb"] == 500.0
    assert info["metal"] is True
    assert info["gpus"]["cuda"] == [{"name": "NVIDIA H100", "memory_gb": 80.0}]
    assert info["gpus"]["rocm"] == []
    assert info["distributed"]["world_size"] == 1
    assert set(info) >= {"platform", "processor", "cpu_count", "ram_gb", "disk_free_gb", "metal", "gpus", "distributed"}


def test_detect_hardware_probes_use_subprocess_timeouts(monkeypatch):
    captured = {}

    def fake_run(cmd, **kwargs):
        captured["cmd"] = list(cmd)
        captured["timeout"] = kwargs.get("timeout")

        class R:
            returncode = 1
            stdout = ""
            stderr = ""

        return R()

    monkeypatch.setattr(hardware.subprocess, "run", fake_run)
    # Probe something real; failure must be graceful.
    assert hardware._run_command(["definitely-not-a-real-binary-xyz"]) is None
    assert captured["timeout"] == hardware.PROBE_TIMEOUT_SECONDS


def test_detect_ram_gb_parses_sysctl_and_is_none_on_failure(monkeypatch):
    monkeypatch.setattr(hardware, "_run_command", lambda cmd: "17179869184")
    assert hardware._detect_ram_gb() == pytest.approx(16.0)

    monkeypatch.setattr(hardware, "_run_command", lambda cmd: None)
    assert hardware._detect_ram_gb() is None

    monkeypatch.setattr(hardware, "_run_command", lambda cmd: "not-a-number")
    assert hardware._detect_ram_gb() is None


def test_detect_metal_is_conservative(monkeypatch):
    monkeypatch.setattr(platform, "system", lambda: "Darwin")
    monkeypatch.setattr(platform, "machine", lambda: "arm64")
    assert hardware._detect_metal() is True

    monkeypatch.setattr(platform, "machine", lambda: "x86_64")
    assert hardware._detect_metal() is None  # unknown, not a hard False

    monkeypatch.setattr(platform, "system", lambda: "Linux")
    monkeypatch.setattr(platform, "machine", lambda: "x86_64")
    assert hardware._detect_metal() is False


def test_detect_cuda_gpus_parses_nvidia_smi(monkeypatch):
    csv_out = "NVIDIA H100 80GB HBM3, 81559\nNVIDIA A100, 40960\n"
    monkeypatch.setattr(hardware, "_run_command", lambda cmd: csv_out)
    gpus = hardware._detect_cuda_gpus()
    assert gpus == [
        {"name": "NVIDIA H100 80GB HBM3", "memory_gb": round(81559 / 1024, 2)},
        {"name": "NVIDIA A100", "memory_gb": round(40960 / 1024, 2)},
    ]

    monkeypatch.setattr(hardware, "_run_command", lambda cmd: None)
    assert hardware._detect_cuda_gpus() == []


def test_detect_distributed_env_reads_torchrun_vars(monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "4")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "2")
    monkeypatch.setenv("MASTER_ADDR", "10.0.0.1")
    env = hardware._detect_distributed_env()
    assert env["world_size"] == 4
    assert env["num_nodes"] == 2
    assert env["master_addr"] == "10.0.0.1"

    monkeypatch.delenv("WORLD_SIZE", raising=False)
    monkeypatch.delenv("LOCAL_WORLD_SIZE", raising=False)
    monkeypatch.delenv("MASTER_ADDR", raising=False)
    env = hardware._detect_distributed_env()
    assert env["world_size"] == 1
    assert env["num_nodes"] == 1


def test_detect_distributed_env_handles_garbage(monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "many")
    env = hardware._detect_distributed_env()
    assert env["world_size"] == 1


# ---------------------------------------------------------------------------
# estimation helpers
# ---------------------------------------------------------------------------


def test_parse_params_b_extracts_size_from_model_names():
    assert hardware.parse_params_b("Qwen/Qwen3-0.6B") == pytest.approx(0.6)
    assert hardware.parse_params_b("Qwen/Qwen2.5-3B-Instruct") == pytest.approx(3.0)
    assert hardware.parse_params_b("meta-llama/Llama-3.1-8B") == pytest.approx(8.0)
    assert hardware.parse_params_b("some-org/mystery-model") is None
    assert hardware.parse_params_b(None) is None


def test_estimate_training_memory_gb_is_bf16_loRA_heuristic():
    est = hardware.estimate_training_memory_gb(1.0)
    assert est is not None
    assert est > hardware.BF16_BYTES_PER_PARAM  # includes overhead
    assert hardware.estimate_training_memory_gb(None) is None


# ---------------------------------------------------------------------------
# doctor
# ---------------------------------------------------------------------------


class _TmpRootProject(ProjectConfig):
    """ProjectConfig with data_dir kept under tmp_path instead of REPO_ROOT/artifacts."""

    @property
    def data_dir(self) -> Path:
        return self.root / "artifacts"


@pytest.fixture()
def project(tmp_path):
    models = {
        "tiny": {
            "base_model": "Qwen/Qwen3-0.6B",
            "preset": "lora_0.6b_bf16",
        },
        "mid": {
            "base_model": "Qwen/Qwen2.5-3B-Instruct",
            "preset": "lora_1.7b_bf16",
        },
        "huge": {
            "base_model": "acme/70b-behemoth",
            "preset": "lora_3b_4b_bf16",
        },
        "mystery": {
            "base_model": "acme/unreleased-model",
            "preset": "lora_1.7b_bf16",
        },
    }
    proj = _TmpRootProject(
        name="probe",
        root=tmp_path,
        raw={"name": "probe"},
        models=models,
        teacher={"base_url": "http://127.0.0.1:1235/v1", "model": "auto", "temperature": 0.2},
        dataset={
            "schema_path": "schema/output.schema.json",
            "teacher_system_prompt": "prompts/teacher_system.txt",
            "student_system_prompt": "prompts/student_system.txt",
        },
    )
    schema = proj.root / "schema"
    schema.mkdir()
    (schema / "output.schema.json").write_text("{}")
    prompts = proj.root / "prompts"
    prompts.mkdir()
    (prompts / "teacher_system.txt").write_text("t")
    (prompts / "student_system.txt").write_text("s")
    return proj


def test_doctor_returns_schema_and_is_json_serializable(project, monkeypatch):
    monkeypatch.setattr(hardware, "detect_hardware", lambda: _fake_inventory())
    monkeypatch.setattr(hardware, "_hf_hub_cache_dir", lambda: Path("/nonexistent-cache"))
    report = hardware.doctor(project)
    json.dumps(report)

    assert report["project"] == "probe"
    assert report["python"]["ok"] is True
    assert set(report["dependencies"]) >= {"mlx", "pyyaml"}
    assert set(report["model_cache"]) == {"tiny", "mid", "huge", "mystery"}
    assert report["teacher"]["configured"] is True
    assert report["gguf_tools"]
    assert set(report["recommendation"]) >= {
        "alias", "backend", "preset", "estimated_memory_gb", "available_memory_gb", "fit", "notes",
    }


def test_doctor_python_ok_matches_repo_requires_python(project, monkeypatch):
    monkeypatch.setattr(hardware, "detect_hardware", lambda: _fake_inventory())
    monkeypatch.setattr(hardware, "_hf_hub_cache_dir", lambda: Path("/nonexistent-cache"))
    report = hardware.doctor(project)
    assert report["python"]["ok"] == (sys.version_info >= (3, 11))
    assert report["python"]["required"].startswith(">=")


def test_doctor_dependency_versions_graceful_when_missing(project, monkeypatch):
    import importlib.metadata

    monkeypatch.setattr(hardware, "detect_hardware", lambda: _fake_inventory())
    monkeypatch.setattr(hardware, "_hf_hub_cache_dir", lambda: Path("/nonexistent-cache"))

    def boom(_name):
        raise importlib.metadata.PackageNotFoundError(_name)

    monkeypatch.setattr(importlib.metadata, "version", boom)
    report = hardware.doctor(project)
    for entry in report["dependencies"].values():
        assert entry["installed"] is False
        assert entry["version"] is None


def test_doctor_model_cache_detects_snapshot_dir(project, monkeypatch, tmp_path):
    monkeypatch.setattr(hardware, "detect_hardware", lambda: _fake_inventory())
    cache = tmp_path / "hub"
    (cache / "models--Qwen--Qwen3-0.6B" / "snapshots").mkdir(parents=True)
    monkeypatch.setattr(hardware, "_hf_hub_cache_dir", lambda: cache)

    report = hardware.doctor(project)
    assert report["model_cache"]["tiny"]["cached"] is True
    assert report["model_cache"]["mid"]["cached"] is False
    assert report["model_cache"]["tiny"]["cache_dir"].endswith("models--Qwen--Qwen3-0.6B")


def test_doctor_teacher_check_is_config_only_and_masks_secrets(project, monkeypatch):
    monkeypatch.setattr(hardware, "detect_hardware", lambda: _fake_inventory())
    monkeypatch.setattr(hardware, "_hf_hub_cache_dir", lambda: Path("/nonexistent-cache"))

    report = hardware.doctor(project)
    assert report["teacher"]["configured"] is True
    assert report["teacher"]["model"] == "auto"
    assert "inference" in report["teacher"]["note"]

    project.teacher = {"base_url": "http://user:secret@127.0.0.1:1235/v1", "model": "auto"}
    report = hardware.doctor(project)
    assert "secret" not in report["teacher"]["base_url"]

    project.teacher = {}
    report = hardware.doctor(project)
    assert report["teacher"]["configured"] is False


def test_doctor_dataset_readiness_reflects_files(project, monkeypatch):
    monkeypatch.setattr(hardware, "detect_hardware", lambda: _fake_inventory())
    monkeypatch.setattr(hardware, "_hf_hub_cache_dir", lambda: Path("/nonexistent-cache"))

    report = hardware.doctor(project)
    assert report["dataset"]["schema_ok"] is True
    assert report["dataset"]["prompts_ok"] is True
    assert report["dataset"]["processed_ok"] is False
    assert report["dataset"]["ready"] is False

    processed = project.data_dir / "processed"
    processed.mkdir(parents=True)
    (processed / "train.jsonl").write_text("{}\n")
    (processed / "valid.jsonl").write_text("{}\n")
    report = hardware.doctor(project)
    assert report["dataset"]["processed_ok"] is True
    assert report["dataset"]["ready"] is True


def test_doctor_gguf_tools_use_shutil_which(project, monkeypatch):
    monkeypatch.setattr(hardware, "detect_hardware", lambda: _fake_inventory())
    monkeypatch.setattr(hardware, "_hf_hub_cache_dir", lambda: Path("/nonexistent-cache"))
    monkeypatch.setattr(
        hardware.shutil, "which", lambda name: f"/usr/local/bin/{name}" if name == "llama-quantize" else None
    )
    report = hardware.doctor(project)
    assert report["gguf_tools"]["llama-quantize"]["available"] is True
    assert report["gguf_tools"]["llama-cli"]["available"] is False


def test_doctor_recommends_largest_alias_that_fits_on_metal(project, monkeypatch):
    monkeypatch.setattr(hardware, "detect_hardware", lambda: _fake_inventory(ram_gb=32.0, metal=True))
    monkeypatch.setattr(hardware, "_hf_hub_cache_dir", lambda: Path("/nonexistent-cache"))
    rec = hardware.doctor(project)["recommendation"]
    # 0.6B and 3B fit in 32GB under the bf16-LoRA heuristic; 70B does not.
    assert rec["alias"] == "mid"
    assert rec["backend"] == "mlx"
    assert rec["preset"] == "lora_1.7b_bf16"
    assert rec["fit"] == "fits_estimated"
    assert rec["available_memory_gb"] == 32.0


def test_doctor_falls_back_to_smallest_alias_with_may_not_fit_flag(project, monkeypatch):
    monkeypatch.setattr(hardware, "detect_hardware", lambda: _fake_inventory(ram_gb=1.0, metal=True))
    monkeypatch.setattr(hardware, "_hf_hub_cache_dir", lambda: Path("/nonexistent-cache"))
    rec = hardware.doctor(project)["recommendation"]
    assert rec["alias"] == "tiny"
    assert rec["fit"] == "may_not_fit"
    # No hard ceiling: still report a suggestion with an explicit warning.
    assert any("not" in n.lower() or "exceed" in n.lower() for n in rec["notes"])


def test_doctor_unknown_model_size_yields_unknown_fit(project, monkeypatch):
    monkeypatch.setattr(hardware, "detect_hardware", lambda: _fake_inventory(ram_gb=32.0, metal=True))
    monkeypatch.setattr(hardware, "_hf_hub_cache_dir", lambda: Path("/nonexistent-cache"))
    rec = hardware.doctor(project)["recommendation"]
    assert rec["alias"] != "mystery"
    # Mystery must not be silently treated as fitting or failing.
    per_model = hardware._evaluate_models(project, hardware.detect_hardware())
    assert per_model["mystery"]["estimated_memory_gb"] is None
    assert per_model["mystery"]["fit"] == "unknown"


def test_doctor_manual_override_drives_estimate(project, monkeypatch):
    monkeypatch.setattr(hardware, "detect_hardware", lambda: _fake_inventory(ram_gb=32.0, metal=True))
    monkeypatch.setattr(hardware, "_hf_hub_cache_dir", lambda: Path("/nonexistent-cache"))
    project.models["mystery"]["params_b"] = 4.0
    per_model = hardware._evaluate_models(project, hardware.detect_hardware())
    assert per_model["mystery"]["params_b"] == pytest.approx(4.0)
    assert per_model["mystery"]["estimated_memory_gb"] is not None


def test_doctor_direct_memory_override_skips_param_math(project, monkeypatch):
    monkeypatch.setattr(hardware, "detect_hardware", lambda: _fake_inventory(ram_gb=32.0, metal=True))
    monkeypatch.setattr(hardware, "_hf_hub_cache_dir", lambda: Path("/nonexistent-cache"))
    project.models["mystery"]["estimated_memory_gb"] = 5.5
    per_model = hardware._evaluate_models(project, hardware.detect_hardware())
    assert per_model["mystery"]["estimated_memory_gb"] == pytest.approx(5.5)
    assert per_model["mystery"]["estimate_source"] == "manual_override"


def test_doctor_does_not_claim_fit_from_distributed_gpu_aggregate(project, monkeypatch):
    hw = _fake_inventory(
        platform="linux",
        processor="x86_64",
        metal=False,
        ram_gb=48.0,
        gpus={"cuda": [{"name": "A100", "memory_gb": 40.0}, {"name": "A100", "memory_gb": 40.0}], "rocm": []},
        distributed={"world_size": 2, "num_nodes": 1, "master_addr": "10.0.0.1"},
    )
    monkeypatch.setattr(hardware, "detect_hardware", lambda: hw)
    monkeypatch.setattr(hardware, "_hf_hub_cache_dir", lambda: Path("/nonexistent-cache"))

    report = hardware.doctor(project)
    rec = report["recommendation"]
    # Single-device memory (40GB), never the 80GB aggregate.
    assert rec["available_memory_gb"] == pytest.approx(40.0)
    assert rec["backend"] == "cuda"
    assert any("aggregate" in n for n in rec["notes"])
    assert any("distributed" in n.lower() for n in rec["notes"])


def test_doctor_backend_none_without_training_memory_signal(project, monkeypatch):
    hw = _fake_inventory(platform="linux", processor="x86_64", metal=False, ram_gb=None, disk_free_gb=10.0)
    monkeypatch.setattr(hardware, "detect_hardware", lambda: hw)
    monkeypatch.setattr(hardware, "_hf_hub_cache_dir", lambda: Path("/nonexistent-cache"))
    rec = hardware.doctor(project)["recommendation"]
    assert rec["backend"] is None
    assert rec["alias"] is None
    assert rec["fit"] == "unknown"


def test_doctor_never_raises_on_broken_project(project, monkeypatch):
    monkeypatch.setattr(hardware, "detect_hardware", lambda: _fake_inventory())
    monkeypatch.setattr(hardware, "_hf_hub_cache_dir", lambda: Path("/nonexistent-cache"))
    project.models = {}
    project.teacher = {}
    project.dataset = {}
    report = hardware.doctor(project)
    assert report["recommendation"]["alias"] is None
    assert report["model_cache"] == {}
    assert report["teacher"]["configured"] is False