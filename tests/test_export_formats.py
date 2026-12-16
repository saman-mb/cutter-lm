"""Mock-only tests for transactional MLX/GGUF exports (no installs, downloads, or inference)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from core.config import ProjectConfig
from core.export import fuse as fuse_mod
from core.export.fuse import fuse_and_quantize

CHAT_TEMPLATE = "{% for message in messages %}{{ message['content'] }}{% endfor %}"


def _write_tokenizer_files(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "tokenizer_config.json").write_text(
        json.dumps({"chat_template": CHAT_TEMPLATE, "tokenizer_class": "Qwen2TokenizerFast"})
    )
    (directory / "tokenizer.json").write_text("{}")


def _install_fake_subprocess(monkeypatch, fail_on: str | None = None) -> list[list[str]]:
    """Replace subprocess.run with a recorder that fakes mlx_lm and llama.cpp CLIs."""
    calls: list[list[str]] = []

    def run(cmd, check=False, **kwargs):
        argv = [str(c) for c in cmd]
        calls.append(argv)
        joined = " ".join(argv)
        if fail_on is not None and (fail_on in joined or any(fail_on in arg for arg in argv)):
            raise subprocess.CalledProcessError(1, argv)
        if "mlx_lm" in argv:
            if "fuse" in argv:
                out = Path(argv[argv.index("--save-path") + 1])
                _write_tokenizer_files(out)
                (out / "model.safetensors").write_bytes(b"bf16-weights")
            else:  # mlx_lm convert (quantize)
                out = Path(argv[argv.index("--mlx-path") + 1])
                _write_tokenizer_files(out)
                (out / "model.safetensors").write_bytes(b"quantized-weights")
        elif len(argv) > 1 and argv[1].endswith("convert_hf_to_gguf.py"):
            out = Path(argv[argv.index("--outfile") + 1])
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(b"gguf-f16")
        elif Path(argv[0]).name == "llama-quantize":
            Path(argv[2]).write_bytes(b"gguf-quantized")
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(fuse_mod.subprocess, "run", run)
    return calls


@pytest.fixture
def env(tmp_path, monkeypatch):
    run_dir = tmp_path / "artifacts" / "demo" / "runs" / "r1"
    run_dir.mkdir(parents=True)
    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir()
    (run_dir / "run.json").write_text(
        json.dumps(
            {
                "run_id": "r1",
                "base_model": "Qwen/Qwen3-0.6B",
                "model_alias": "demo",
                "adapter_dir": str(adapter_dir),
                "git_sha": "abc1234",
            }
        )
    )
    project = ProjectConfig(name="demo", root=tmp_path, raw={}, export_cfg={})
    project.resolve_run_dir = lambda rid: run_dir

    llama_cpp_dir = tmp_path / "llama.cpp"
    llama_cpp_dir.mkdir()
    (llama_cpp_dir / "convert_hf_to_gguf.py").write_text("# stub converter")
    quantize_bin = llama_cpp_dir / "llama-quantize"
    quantize_bin.write_text("#!/bin/sh\nexit 0\n")
    quantize_bin.chmod(0o755)

    return SimpleNamespace(
        project=project,
        run_dir=run_dir,
        llama_cpp_dir=llama_cpp_dir,
        monkeypatch=monkeypatch,
    )


def _read_manifest(directory: Path) -> dict:
    return json.loads((directory / "manifest.json").read_text())


def _snapshot(directory: Path) -> dict[str, str]:
    """Relative-path -> content map so tests can assert a directory survived byte-exact."""
    return {
        str(p.relative_to(directory)): p.read_text()
        for p in sorted(directory.rglob("*"))
        if p.is_file()
    }


def _fail_renames_when(env, predicate) -> None:
    """Make Path.rename raise OSError whenever predicate(src, dst) holds."""
    real_rename = Path.rename

    def fake_rename(self, target):
        if predicate(self, Path(target)):
            raise OSError(18, "simulated rename failure", str(self))
        return real_rename(self, target)

    env.monkeypatch.setattr(Path, "rename", fake_rename)


def _fail_write_when(env, predicate) -> None:
    """Make Path.write_text raise OSError whenever predicate(path) holds."""
    real_write_text = Path.write_text

    def fake_write_text(self, data, *args, **kwargs):
        if predicate(self):
            raise OSError(28, "simulated write failure", str(self))
        return real_write_text(self, data, *args, **kwargs)

    env.monkeypatch.setattr(Path, "write_text", fake_write_text)


def _assert_no_engine_inference(calls: list[list[str]]) -> None:
    for argv in calls:
        joined = " ".join(argv)
        assert "generate" not in joined, joined
        assert "llama-cli" not in joined, joined
        assert "mlx_lm.generate" not in joined, joined


def test_default_formats_keep_legacy_mlx4_output_and_versioned_manifest(env):
    calls = _install_fake_subprocess(env.monkeypatch)

    result = fuse_and_quantize(env.project, "r1")

    assert result == env.run_dir / "fused-4bit"
    manifest = _read_manifest(env.run_dir / "fused-4bit")
    assert manifest["manifest_version"] == 2
    assert manifest["format"] == "mlx4"
    assert manifest["quantize_bits"] == 4
    # Relative SHA256 manifest: keys are relative to the export directory.
    for name, entry in manifest["files"].items():
        assert not name.startswith("/")
        assert ".." not in Path(name).parts
        assert set(entry) == {"bytes", "sha256"}
        assert len(entry["sha256"]) == 64
    # Tokenizer / chat template metadata is recorded.
    assert "tokenizer.json" in manifest["tokenizer"]["files"]
    assert manifest["tokenizer"]["chat_template_present"] is True
    assert manifest["tokenizer"]["chat_template"] == CHAT_TEMPLATE
    # Verification is opt-in and never marked without a gateway check.
    assert manifest["verified"] is False
    assert manifest["verification"]["reason"] == "verification_disabled"
    # run.json keeps the legacy fused_model_dir/manifest_path keys.
    meta = json.loads((env.run_dir / "run.json").read_text())
    assert meta["fused_model_dir"] == str(env.run_dir / "fused-4bit")
    assert meta["manifest_path"].endswith("manifest.json")
    _assert_no_engine_inference(calls)


def test_formats_keyword_exports_mlx4_mlx8_and_gguf_transactionally(env):
    calls = _install_fake_subprocess(env.monkeypatch)

    fuse_and_quantize(
        env.project,
        "r1",
        formats=["mlx4", "mlx8", "gguf"],
        llama_cpp_dir=str(env.llama_cpp_dir),
    )

    for name in ("fused-4bit", "fused-8bit", "fused-gguf"):
        assert (env.run_dir / name / "manifest.json").is_file(), name
    mlx8_manifest = _read_manifest(env.run_dir / "fused-8bit")
    assert mlx8_manifest["format"] == "mlx8" and mlx8_manifest["quantize_bits"] == 8
    gguf_manifest = _read_manifest(env.run_dir / "fused-gguf")
    assert gguf_manifest["format"] == "gguf"
    assert gguf_manifest["gguf_quant_type"] == "Q4_K_M"
    assert gguf_manifest["llama_cpp_dir"] == str(env.llama_cpp_dir)
    assert list((env.run_dir / "fused-gguf").glob("*.gguf"))
    assert gguf_manifest["tokenizer"]["chat_template_present"] is True

    # Pinned llama.cpp entry points invoked via argv (script path, not shell string).
    convert_calls = [c for c in calls if c[1].endswith("convert_hf_to_gguf.py")]
    quant_calls = [c for c in calls if Path(c[0]).name == "llama-quantize"]
    assert len(convert_calls) == 1
    assert convert_calls[0][3:5] == ["--outtype", "f16"]
    assert len(quant_calls) == 1
    assert quant_calls[0][-1] == "Q4_K_M"

    # Staging directory is removed and BF16 is not retained unless configured.
    assert not list(env.run_dir.glob(".export-staging-*"))
    assert not (env.run_dir / "fused-bf16").exists()
    _assert_no_engine_inference(calls)


def test_gguf_format_requires_llama_cpp_dir(env):
    _install_fake_subprocess(env.monkeypatch)
    with pytest.raises(ValueError, match="llama_cpp_dir"):
        fuse_and_quantize(env.project, "r1", formats=["gguf"])


def test_unknown_format_is_rejected(env):
    _install_fake_subprocess(env.monkeypatch)
    with pytest.raises(ValueError, match="Unsupported export format"):
        fuse_and_quantize(env.project, "r1", formats=["mlx4", "awq"])


def test_failure_preserves_previous_exports_and_removes_staging(env):
    stale = env.run_dir / "fused-4bit"
    stale.mkdir()
    (stale / "sentinel").write_text("previous valid export")
    (stale / "manifest.json").write_text(json.dumps({"manifest_version": 2, "format": "mlx4"}))

    _install_fake_subprocess(env.monkeypatch, fail_on="--q-bits 8")

    with pytest.raises(subprocess.CalledProcessError):
        fuse_and_quantize(env.project, "r1", formats=["mlx4", "mlx8"])

    # Previous valid output is untouched; the failed format left nothing behind.
    assert (stale / "sentinel").read_text() == "previous valid export"
    assert json.loads((stale / "manifest.json").read_text())["format"] == "mlx4"
    assert not (env.run_dir / "fused-8bit").exists()
    assert not list(env.run_dir.glob(".export-staging-*"))
    assert not list(env.run_dir.glob("*.old"))


def test_reexport_replaces_previous_valid_output_atomically(env):
    stale = env.run_dir / "fused-4bit"
    stale.mkdir()
    (stale / "sentinel").write_text("previous valid export")

    _install_fake_subprocess(env.monkeypatch)
    fuse_and_quantize(env.project, "r1", formats=["mlx4"])

    assert not (stale / "sentinel").exists()
    assert (stale / "manifest.json").is_file()
    assert not list(env.run_dir.glob("*.old"))


def test_promotion_failure_rolls_back_whole_batch(env):
    """A failure promoting the second format must restore the entire batch."""
    stale4 = env.run_dir / "fused-4bit"
    stale4.mkdir()
    (stale4 / "sentinel").write_text("previous valid 4bit")
    (stale4 / "manifest.json").write_text(json.dumps({"manifest_version": 2, "format": "mlx4"}))
    stale8 = env.run_dir / "fused-8bit"
    stale8.mkdir()
    (stale8 / "sentinel").write_text("previous valid 8bit")
    # An unrelated .old directory must never be touched by rollback logic.
    unrelated_old = env.run_dir / "fused-4bit.old"
    unrelated_old.mkdir()
    (unrelated_old / "keep").write_text("unrelated backup")
    old_run_json = (env.run_dir / "run.json").read_text()

    _install_fake_subprocess(env.monkeypatch)
    fail_dst = env.run_dir / "fused-8bit"
    _fail_renames_when(
        env,
        lambda src, dst: dst == fail_dst and ".export-staging-" in str(src),
    )

    with pytest.raises(OSError):
        fuse_and_quantize(env.project, "r1", formats=["mlx4", "mlx8"])

    # Every previous export and the run metadata survive byte-exactly.
    assert _snapshot(stale4) == {
        "sentinel": "previous valid 4bit",
        "manifest.json": json.dumps({"manifest_version": 2, "format": "mlx4"}),
    }
    assert (stale8 / "sentinel").read_text() == "previous valid 8bit"
    assert (env.run_dir / "run.json").read_text() == old_run_json
    assert (unrelated_old / "keep").read_text() == "unrelated backup"
    # Newly promoted content is removed; staging and rollback dirs are cleaned up.
    assert not list(env.run_dir.glob(".export-staging-*"))
    assert not list(env.run_dir.glob(".export-rollback-*"))


def test_run_json_replacement_failure_restores_previous_metadata(env):
    """A failure while replacing run.json must roll back the promoted formats too."""
    stale4 = env.run_dir / "fused-4bit"
    stale4.mkdir()
    (stale4 / "sentinel").write_text("previous valid 4bit")
    old_run_json = (env.run_dir / "run.json").read_text()

    _install_fake_subprocess(env.monkeypatch)
    run_json = env.run_dir / "run.json"
    _fail_write_when(env, lambda p: p == run_json)

    with pytest.raises(OSError):
        fuse_and_quantize(env.project, "r1", formats=["mlx4", "mlx8"])

    assert (env.run_dir / "run.json").read_text() == old_run_json
    assert (stale4 / "sentinel").read_text() == "previous valid 4bit"
    assert not (stale4 / "manifest.json").exists()
    assert not (env.run_dir / "fused-8bit").exists()
    assert not list(env.run_dir.glob(".export-staging-*"))
    assert not list(env.run_dir.glob(".export-rollback-*"))


def test_failed_restore_preserves_backups_for_recovery(env):
    """If restoring a target itself fails, its backup must be preserved, not deleted."""
    stale4 = env.run_dir / "fused-4bit"
    stale4.mkdir()
    (stale4 / "sentinel").write_text("previous valid 4bit")
    stale8 = env.run_dir / "fused-8bit"
    stale8.mkdir()
    (stale8 / "sentinel").write_text("previous valid 8bit")
    old_run_json = (env.run_dir / "run.json").read_text()

    _install_fake_subprocess(env.monkeypatch)

    def fail(src: Path, dst: Path) -> bool:
        # Second-format promotion fails ...
        promote_fails = ".export-staging-" in str(src) and dst == env.run_dir / "fused-8bit"
        # ... and restoring the fused-4bit backup also fails.
        restore_fails = ".export-rollback-" in str(src) and dst == stale4
        return promote_fails or restore_fails

    _fail_renames_when(env, fail)

    with pytest.raises(OSError):
        fuse_and_quantize(env.project, "r1", formats=["mlx4", "mlx8"])

    # Targets whose restore succeeded are back in place ...
    assert (stale8 / "sentinel").read_text() == "previous valid 8bit"
    assert (env.run_dir / "run.json").read_text() == old_run_json
    # ... the un-restorable target's backup survives in the preserved rollback dir.
    assert not stale4.exists()
    rollback_dirs = list(env.run_dir.glob(".export-rollback-*"))
    assert len(rollback_dirs) == 1
    preserved = rollback_dirs[0] / "fused-4bit" / "sentinel"
    assert preserved.read_text() == "previous valid 4bit"


def _enable_gateway_verify(project: ProjectConfig) -> None:
    project.export_cfg["verify"] = {
        "enabled": True,
        "gateway_base_url": "https://gateway.test/v1",
        "api_key_env": "TEST_GATEWAY_KEY",
        "model_map": {"mlx4": "demo-mlx4-gateway"},
        "prompt": "Reply with OK.",
    }


def test_gateway_reply_is_labeled_smoke_test_not_artifact_verification(env):
    _install_fake_subprocess(env.monkeypatch)
    _enable_gateway_verify(env.project)
    env.monkeypatch.setenv("TEST_GATEWAY_KEY", "secret")
    seen: list[tuple[str, str]] = []

    def fake_gateway(base_url, api_key, model, prompt, **kwargs):
        seen.append((model, prompt))
        return "OK"

    env.monkeypatch.setattr(fuse_mod, "_chat_completion_via_gateway", fake_gateway)

    fuse_and_quantize(env.project, "r1", formats=["mlx4"])

    assert seen == [("demo-mlx4-gateway", "Reply with OK.")]
    manifest = _read_manifest(env.run_dir / "fused-4bit")
    # A nonempty gateway reply only proves the gateway endpoint answered; it is
    # recorded as a smoke test and never as an artifact-verification claim.
    assert manifest["verified"] is False
    assert manifest["verification"]["status"] == "gateway_smoke_test"
    assert manifest["verification"]["gateway_model"] == "demo-mlx4-gateway"
    assert manifest["verification"]["artifact_verified"] is False


def test_verification_never_marks_verified_without_successful_output(env):
    _install_fake_subprocess(env.monkeypatch)
    _enable_gateway_verify(env.project)
    env.monkeypatch.setenv("TEST_GATEWAY_KEY", "secret")
    env.monkeypatch.setattr(
        fuse_mod, "_chat_completion_via_gateway", lambda *a, **k: "   "
    )

    fuse_and_quantize(env.project, "r1", formats=["mlx4"])

    manifest = _read_manifest(env.run_dir / "fused-4bit")
    assert manifest["verified"] is False
    assert manifest["verification"]["reason"] == "empty_gateway_response"


def test_verification_requires_explicit_model_mapping(env):
    _install_fake_subprocess(env.monkeypatch)
    _enable_gateway_verify(env.project)
    env.project.export_cfg["verify"]["model_map"] = {}

    fuse_and_quantize(env.project, "r1", formats=["mlx4"])

    manifest = _read_manifest(env.run_dir / "fused-4bit")
    assert manifest["verified"] is False
    assert manifest["verification"]["reason"] == "no_gateway_model_mapping"


def test_dry_run_returns_primary_target_without_running(env):
    calls = _install_fake_subprocess(env.monkeypatch)

    result = fuse_and_quantize(env.project, "r1", dry_run=True, formats=["mlx4", "mlx8"])

    assert calls == []
    assert result == env.run_dir / "fused-4bit"
    assert not (env.run_dir / "fused-4bit").exists()