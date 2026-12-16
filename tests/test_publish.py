"""Source-named tests for core/export/publish.py (privacy-preserving HF publication).

Every Hugging Face operation is mocked via `core.export.publish._create_hf_api`;
no test performs network access or real uploads.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest
import yaml

import core.config as core_config
from core.config import load_project
from core.export import publish as publish_mod
from core.export.publish import (
    PublishPrivacyError,
    prepare_package,
    publish_model,
    publish_package,
)
from core.registry.ledger import append_run


class FakeHfApi:
    """Records every HF call; never touches the network."""

    def __init__(self) -> None:
        self.created: list[dict] = []
        self.uploads: list[dict] = []

    def create_repo(self, **kwargs):
        self.created.append(kwargs)
        return f"https://huggingface.co/{kwargs['repo_id']}"

    def upload_folder(self, **kwargs):
        self.uploads.append(kwargs)
        return f"https://huggingface.co/{kwargs['repo_id']}/tree/main"


def _png_bytes(chunks: list[tuple[bytes, bytes]]) -> bytes:
    out = bytearray(b"\x89PNG\r\n\x1a\n")
    for ctype, payload in chunks:
        out += struct.pack(">I", len(payload)) + ctype + payload
        out += struct.pack(">I", 0)  # CRC placeholder; sanitizer only checks chunk framing
    return bytes(out)


def make_project(tmp_path: Path, monkeypatch, *, publish_extra: dict | None = None) -> object:
    repo_root = tmp_path / "repo"
    proj_dir = repo_root / "projects" / "nutribot"
    proj_dir.mkdir(parents=True)
    cfg: dict = {
        "name": "nutribot",
        "models": {"qwen3-0.6b": {"base_model": "Qwen/Qwen3-0.6B", "preset": "lora_0.6b_bf16"}},
        "teacher": {"base_url": "http://127.0.0.1:1235/v1", "model": "auto"},
        "export": {"quantize_bits": 4, "quantize_group_size": 64},
        "eval": {"metric_patterns": {"pass_rate": "pass rate:\\s*([0-9.]+)%" }},
        "publish": {
            "hf_repo_template": "ginjin/{project}-{model}-4bit",
            "private": True,
        },
    }
    if publish_extra:
        cfg["publish"].update(publish_extra)
    (proj_dir / "project.yaml").write_text(yaml.safe_dump(cfg))
    monkeypatch.setattr(core_config, "REPO_ROOT", repo_root)
    return load_project("nutribot", repo_root=repo_root)


def make_run(
    project,
    run_id: str = "20260101-nutribot-qwen3-0.6b",
    *,
    fused_meta: str | None = "PLACEHOLDER",
    with_benchmark: bool = False,
) -> Path:
    """Create a run directory plus fused model dir; returns the run dir."""
    run_dir = project.runs_dir / run_id
    run_dir.mkdir(parents=True)
    fused_dir = run_dir / "fused-4bit"
    fused_dir.mkdir()
    (fused_dir / "config.json").write_text(json.dumps({"model_type": "qwen3"}))
    (fused_dir / "model.safetensors").write_bytes(b"\x00fake-weights")
    (fused_dir / "tokenizer.json").write_text(json.dumps({"vocab": {"a": 0}}))
    (fused_dir / "manifest.json").write_text(
        json.dumps({"quantize_bits": 4, "quantize_group_size": 64, "total_mb": 348.2})
    )
    (run_dir / "eval.log").write_text("step 800: loss 1.23 from /Users/secret/log\n")

    data_dir = project.data_dir / "processed"
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "train.jsonl").write_text('{"a":1}\n{"a":2}\n{"a":3}\n')
    (data_dir / "valid.jsonl").write_text('{"a":4}\n')

    meta: dict = {
        "run_id": run_id,
        "project": project.name,
        "model_alias": "qwen3-0.6b",
        "base_model": "Qwen/Qwen3-0.6B",
        "preset": "lora_0.6b_bf16",
        "git_sha": "abc1234",
        "data_dir": str(data_dir),
        "lora_config": str(run_dir / "lora_config.yaml"),
    }
    if fused_meta != "MISSING":
        meta["fused_model_dir"] = str(fused_dir) if fused_meta == "PLACEHOLDER" else fused_meta
    (run_dir / "lora_config.yaml").write_text(
        yaml.safe_dump(
            {
                "model": "Qwen/Qwen3-0.6B",
                "data": str(data_dir),
                "fine_tune_type": "lora",
                "iters": 800,
                "learning_rate": 1.5e-4,
                "batch_size": 8,
                "max_seq_length": 1024,
                "lora_parameters": {"rank": 16, "alpha": 32, "dropout": 0.05},
            }
        )
    )
    (run_dir / "run.json").write_text(json.dumps(meta, indent=2))

    if with_benchmark:
        reports = run_dir / "eval-reports"
        reports.mkdir()
        payload = _png_bytes(
            [
                (b"IHDR", b"\x00" * 13),
                (b"tEXt", b"Comment\x00built on /Users/secret/machine at 127.0.0.1"),
                (b"IDAT", b"\x01\x02\x03"),
                (b"IEND", b""),
            ]
        )
        (reports / "benchmark.png").write_bytes(payload)
    return run_dir


def make_public_dataset(tmp_path: Path) -> Path:
    ds = tmp_path / "public_dataset"
    ds.mkdir()
    lines = [
        {"input": "how much protein in 200g chicken?", "output": "~62g protein."},
        {"input": "</script><script>alert('pwn')</script>", "output": "safe reply"},
    ]
    (ds / "examples.jsonl").write_text("\n".join(json.dumps(row) for row in lines) + "\n")
    return ds


def install_fake_api(monkeypatch) -> FakeHfApi:
    fake = FakeHfApi()
    monkeypatch.setattr(publish_mod, "_create_hf_api", lambda: fake)
    return fake


# --- fused_model_dir validation -------------------------------------------------


def test_publish_model_rejects_blank_fused_model_dir_before_any_upload(tmp_path, monkeypatch):
    project = make_project(tmp_path, monkeypatch)
    blank_cases = {"blank-0": "", "blank-3": "   ", "blank-4": None}
    for run_id, value in blank_cases.items():
        make_run(project, run_id=run_id, fused_meta=value)
    fake = install_fake_api(monkeypatch)
    for run_id in blank_cases:
        with pytest.raises(ValueError, match="fused_model_dir"):
            publish_model(project, run_id)
    assert fake.created == [] and fake.uploads == []


def test_publish_model_raises_file_not_found_when_fused_dir_absent(tmp_path, monkeypatch):
    project = make_project(tmp_path, monkeypatch)
    make_run(project, fused_meta=str(tmp_path / "gone" / "fused-4bit"))
    with pytest.raises(FileNotFoundError, match="make fuse"):
        publish_model(project, "20260101-nutribot-qwen3-0.6b")


# --- prepare_package: model kind ------------------------------------------------


def test_prepare_package_model_stages_only_allowlisted_public_files(tmp_path, monkeypatch):
    project = make_project(tmp_path, monkeypatch)
    run_dir = make_run(project)
    fused_dir = run_dir / "fused-4bit"
    outside = tmp_path / "secret-weights.safetensors"
    outside.write_bytes(b"do-not-ship")
    (fused_dir / "link.safetensors").symlink_to(outside)
    (fused_dir / "notes.log").write_text("raw log line")
    (fused_dir / "private.json").write_text('{"customer": "private"}')
    (fused_dir / "chat_template.jinja").write_text("{{ messages }}")

    monkeypatch.setattr(
        publish_mod, "_create_hf_api", lambda: pytest.fail("prepare_package must not touch HF")
    )
    pkg = prepare_package(project, "20260101-nutribot-qwen3-0.6b", kind="model")

    names = sorted(p.relative_to(pkg).as_posix() for p in pkg.rglob("*") if p.is_file())
    assert "README.md" in names
    assert "config.json" in names and "model.safetensors" in names
    assert "private.json" not in names
    assert "chat_template.jinja" in names
    assert "tokenizer.json" in names and "manifest.json" in names
    assert "link.safetensors" not in names  # symlinks never followed
    assert "notes.log" not in names  # non-allowlisted suffix excluded
    assert not (pkg / "run.json").exists()
    assert not (pkg / "eval.log").exists()
    assert not (pkg / "secret-weights.safetensors").exists()


def test_prepare_package_model_card_uses_safe_fields_and_marks_unknown(tmp_path, monkeypatch):
    project = make_project(
        tmp_path,
        monkeypatch,
        publish_extra={"purpose": "Log meal photos for a phone app."},
    )
    make_run(project, with_benchmark=True)
    append_run(
        {
            "run_id": "20260101-nutribot-qwen3-0.6b",
            "metrics": {"pass_rate": 94.1, "notes": "free text must not ship", "nested": {"x": 1}},
        },
        repo_root=core_config.REPO_ROOT,
    )
    pkg = prepare_package(project, "20260101-nutribot-qwen3-0.6b", kind="model")
    card = (pkg / "README.md").read_text()

    assert "Qwen/Qwen3-0.6B" in card  # base model
    assert "abc1234" in card  # revision
    assert "Log meal photos for a phone app." in card  # purpose
    assert "pass_rate" in card and "94.1" in card  # measured scalar metric
    assert "free text" not in card  # non-scalar metrics dropped
    assert "4" in card and "64" in card  # quantization bits/group size
    assert "![benchmark](benchmark.png)" in card
    assert (pkg / "benchmark.png").is_file()
    for section in ("Limitations", "Training data", "Training settings", "Hardware", "License"):
        assert section in card
    assert "unknown" in card  # unconfigured fields (limitations/hardware/license) marked unknown


def test_prepare_package_sanitizes_benchmark_png_metadata(tmp_path, monkeypatch):
    project = make_project(tmp_path, monkeypatch)
    make_run(project, with_benchmark=True)
    pkg = prepare_package(project, "20260101-nutribot-qwen3-0.6b", kind="model")
    shipped = (pkg / "benchmark.png").read_bytes()
    assert b"\x89PNG\r\n\x1a\n" in shipped[:8]
    assert b"IHDR" in shipped and b"IDAT" in shipped and b"IEND" in shipped
    assert b"tEXt" not in shipped  # ancillary text chunk stripped
    assert b"secret" not in shipped and b"127.0.0.1" not in shipped


def test_prepare_package_stages_public_dataset_only_when_explicitly_selected(tmp_path, monkeypatch):
    project = make_project(tmp_path, monkeypatch)
    make_run(project)
    run_id = "20260101-nutribot-qwen3-0.6b"
    ds = make_public_dataset(tmp_path)

    pkg_default = prepare_package(project, run_id, kind="model")
    assert not (pkg_default / "dataset").exists()

    pkg_with_ds = prepare_package(project, run_id, kind="model", public_dataset=ds)
    assert (pkg_with_ds / "dataset" / "examples.jsonl").is_file()


def test_prepare_package_is_fresh_on_every_call(tmp_path, monkeypatch):
    project = make_project(tmp_path, monkeypatch)
    make_run(project)
    run_id = "20260101-nutribot-qwen3-0.6b"
    pkg = prepare_package(project, run_id, kind="model")
    (pkg / "stale-junk.txt").write_text("leftover")
    pkg2 = prepare_package(project, run_id, kind="model")
    assert pkg2 == pkg
    assert not (pkg2 / "stale-junk.txt").exists()


def test_prepare_package_refuses_to_stage_private_content(tmp_path, monkeypatch):
    project = make_project(
        tmp_path,
        monkeypatch,
        publish_extra={"purpose": "Contact the teacher server at http://127.0.0.1:1235 first"},
    )
    make_run(project)
    with pytest.raises(PublishPrivacyError, match="127.0.0.1"):
        prepare_package(project, "20260101-nutribot-qwen3-0.6b", kind="model")


# --- prepare_package: dataset kind ----------------------------------------------


def test_prepare_package_dataset_kind_requires_explicit_public_dataset(tmp_path, monkeypatch):
    project = make_project(tmp_path, monkeypatch)
    make_run(project)
    run_id = "20260101-nutribot-qwen3-0.6b"
    with pytest.raises(ValueError, match="public_dataset"):
        prepare_package(project, run_id, kind="dataset")

    ds = make_public_dataset(tmp_path)
    pkg = prepare_package(project, run_id, kind="dataset", public_dataset=ds)
    assert (pkg / "examples.jsonl").is_file()
    assert "examples.jsonl" in (pkg / "README.md").read_text()


# --- prepare_package: space kind --------------------------------------------------


def test_prepare_package_space_kind_builds_static_demo_from_public_examples(tmp_path, monkeypatch):
    project = make_project(tmp_path, monkeypatch)
    make_run(project)
    ds = make_public_dataset(tmp_path)
    pkg = prepare_package(project, "20260101-nutribot-qwen3-0.6b", kind="space", public_dataset=ds)

    readme = (pkg / "README.md").read_text()
    assert "sdk: static" in readme and "app_file: index.html" in readme
    assert (pkg / "index.html").is_file()

    examples_text = (pkg / "examples.json").read_text()
    examples = json.loads(examples_text)  # still valid JSON after escaping
    assert len(examples) == 2
    assert "</script>" not in examples_text  # hostile example payload neutralized
    assert "protein" in examples_text
    assert any("200g chicken" in row.get("input", "") for row in examples)


# --- publish_package ---------------------------------------------------------------


def test_publish_package_uses_explicit_repo_type_and_private_default(tmp_path, monkeypatch):
    fake = install_fake_api(monkeypatch)
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "README.md").write_text("# hi")

    url = publish_package(pkg, repo_id="me/my-dataset", repo_type="dataset", api=fake)
    assert fake.created[0]["repo_type"] == "dataset"
    assert fake.created[0]["private"] is True  # private by default
    assert fake.uploads[0]["folder_path"] == str(pkg)
    assert url.startswith("https://")

    with pytest.raises(ValueError, match="repo_type"):
        publish_package(pkg, repo_id="me/x", repo_type="notebook", api=fake)


def test_publish_package_refuses_directories_containing_symlinks(tmp_path, monkeypatch):
    fake = install_fake_api(monkeypatch)
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    target = tmp_path / "outside.txt"
    target.write_text("private")
    (pkg / "leak.txt").symlink_to(target)
    with pytest.raises(PublishPrivacyError, match="symlink"):
        publish_package(pkg, repo_id="me/x", api=fake)
    assert fake.created == []


# --- publish_model end-to-end (mocked HF) ------------------------------------------


def test_publish_model_uploads_staged_package_not_raw_run_dir(tmp_path, monkeypatch):
    project = make_project(tmp_path, monkeypatch)
    make_run(project)
    fake = install_fake_api(monkeypatch)

    url = publish_model(project, "20260101-nutribot-qwen3-0.6b")
    assert url.startswith("https://")
    assert fake.created[0]["repo_id"] == "ginjin/nutribot-qwen3-0.6b-4bit"
    assert fake.created[0]["private"] is True
    assert fake.created[0]["repo_type"] == "model"
    uploaded = Path(fake.uploads[0]["folder_path"])
    names = {p.name for p in uploaded.rglob("*") if p.is_file()}
    assert "README.md" in names
    assert "run.json" not in names and "eval.log" not in names
    assert uploaded.name.startswith("model-")  # staged under artifacts/publish, not the run dir
    assert uploaded.parent.name == "publish"
    assert "runs" not in uploaded.parts

    # explicit private=False override is honored
    publish_model(project, "20260101-nutribot-qwen3-0.6b", private=False)
    assert fake.created[-1]["private"] is False


def test_publish_model_repo_id_override_wins_over_template(tmp_path, monkeypatch):
    project = make_project(tmp_path, monkeypatch)
    make_run(project)
    fake = install_fake_api(monkeypatch)
    publish_model(project, "20260101-nutribot-qwen3-0.6b", repo_id_override="me/custom-model")
    assert fake.created[-1]["repo_id"] == "me/custom-model"