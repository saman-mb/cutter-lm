"""Source-named tests for core.manifests and ProjectConfig.resolve_run_dir('latest')."""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import pytest

from core.config import ProjectConfig
from core.manifests import (
    MANIFEST_SCHEMA_VERSION,
    sha256_file,
    stable_id,
    stage,
    verify_manifest,
    write_manifest,
)


def _make_project(monkeypatch, tmp_path: Path, name: str = "proj") -> ProjectConfig:
    # Follows the existing test_core.py pattern: patch the module-level REPO_ROOT
    # so artifacts_dir/registry resolve under tmp_path.
    import core.config as config_mod

    monkeypatch.setattr(config_mod, "REPO_ROOT", tmp_path)
    return ProjectConfig(name=name, root=tmp_path / "project", raw={}, models={})


def _write(path: Path, content: str = "data") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# sha256_file
# ---------------------------------------------------------------------------


def test_sha256_file_matches_hashlib(tmp_path: Path):
    p = _write(tmp_path / "blob.bin", "hello")
    expected = hashlib.sha256(b"hello").hexdigest()
    assert sha256_file(p) == expected
    assert sha256_file(str(p)) == expected


def test_sha256_file_missing_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        sha256_file(tmp_path / "nope.bin")


def test_sha256_file_large_streams_in_chunks(tmp_path: Path):
    p = tmp_path / "big.bin"
    chunk = os.urandom(64 * 1024)
    p.write_bytes(chunk * 40)  # ~2.5MB, more than one read chunk
    expected = hashlib.sha256(chunk * 40).hexdigest()
    assert sha256_file(p) == expected


# ---------------------------------------------------------------------------
# stable_id
# ---------------------------------------------------------------------------


def test_stable_id_is_canonical_and_order_independent():
    a = stable_id({"b": 1, "a": [2, {"z": True, "y": None}]})
    b = stable_id({"a": [2, {"y": None, "z": True}], "b": 1})
    assert a == b
    assert len(a) == 64
    int(a, 16)  # valid hex


def test_stable_id_distinguishes_content():
    assert stable_id([1, 2]) != stable_id([1, 3])
    assert stable_id("x") != stable_id('"x"')


def test_stable_id_handles_nested_tuples_and_non_ascii():
    assert stable_id(("t", {"é": (1, 2)})) == stable_id(["t", {"é": [1, 2]}])


# ---------------------------------------------------------------------------
# write_manifest / verify_manifest
# ---------------------------------------------------------------------------


def test_write_manifest_dataset_schema_and_relative_checksums(tmp_path: Path):
    base = tmp_path / "data"
    _write(base / "train.jsonl", '{"id": 1}\n')
    _write(base / "valid.jsonl", '{"id": 2}\n')
    path = write_manifest(
        base / "manifest.json",
        kind="dataset",
        metadata={"rows": 2},
        files=["train.jsonl", "valid.jsonl"],
        base_dir=base,
    )
    assert path == base / "manifest.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert doc["kind"] == "dataset"
    assert doc["schema_version"] == MANIFEST_SCHEMA_VERSION
    assert doc["metadata"] == {"rows": 2}
    assert doc["created_at"]
    assert sorted(doc["files"].keys()) == ["train.jsonl", "valid.jsonl"]
    assert doc["files"]["train.jsonl"]["sha256"] == sha256_file(base / "train.jsonl")
    assert doc["files"]["train.jsonl"]["size_bytes"] == len('{"id": 1}\n')
    # No absolute paths leak into the manifest.
    assert str(base) not in path.read_text(encoding="utf-8")
    assert verify_manifest(path) is True


def test_write_manifest_accepts_mapping_of_relative_to_source_paths(tmp_path: Path):
    base = tmp_path / "run"
    src = tmp_path / "elsewhere"
    _write(src / "report.json", '{"pass": true}')
    path = write_manifest(
        base / "manifest.json",
        kind="evaluation",
        metadata={},
        files={"report.json": src / "report.json"},
        base_dir=base,
    )
    doc = json.loads(path.read_text(encoding="utf-8"))
    # The mapping form lets external sources be checksummed under a
    # manifest-relative name; verify_manifest itself only resolves names
    # relative to the manifest directory.
    assert doc["files"]["report.json"]["sha256"] == sha256_file(src / "report.json")
    assert verify_manifest(path) is False

    # Copying the source under the manifest dir makes it verifiable.
    (base / "report.json").write_text('{"pass": true}', encoding="utf-8")
    assert verify_manifest(path) is True


@pytest.mark.parametrize("kind", ["dataset", "run", "evaluation", "export"])
def test_write_manifest_supported_kinds(kind: str, tmp_path: Path):
    _write(tmp_path / "f.txt", "x")
    path = write_manifest(tmp_path / "m.json", kind=kind, metadata={}, files=["f.txt"], base_dir=tmp_path)
    assert json.loads(path.read_text(encoding="utf-8"))["kind"] == kind


def test_write_manifest_rejects_unknown_kind_and_missing_file(tmp_path: Path):
    _write(tmp_path / "f.txt", "x")
    with pytest.raises(ValueError, match="kind"):
        write_manifest(tmp_path / "m.json", kind="bogus", metadata={}, files=["f.txt"], base_dir=tmp_path)
    with pytest.raises(FileNotFoundError):
        write_manifest(
            tmp_path / "m.json", kind="run", metadata={}, files=["ghost.txt"], base_dir=tmp_path
        )


def test_write_manifest_replaces_existing_atomically(tmp_path: Path):
    _write(tmp_path / "a.txt", "one")
    _write(tmp_path / "b.txt", "two")
    path = write_manifest(tmp_path / "m.json", kind="run", metadata={"v": 1}, files=["a.txt"], base_dir=tmp_path)
    path2 = write_manifest(
        tmp_path / "m.json", kind="run", metadata={"v": 2}, files=["a.txt", "b.txt"], base_dir=tmp_path
    )
    assert path == path2
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert doc["metadata"] == {"v": 2}
    assert sorted(doc["files"].keys()) == ["a.txt", "b.txt"]
    # No temp files left behind next to the manifest.
    assert sorted(p.name for p in tmp_path.iterdir() if p.name.startswith("m.json.")) == []


def test_verify_manifest_detects_tampered_file_missing_file_and_bad_manifest(tmp_path: Path):
    _write(tmp_path / "a.txt", "one")
    _write(tmp_path / "b.txt", "two")
    path = write_manifest(tmp_path / "m.json", kind="export", metadata={}, files=["a.txt", "b.txt"], base_dir=tmp_path)
    assert verify_manifest(path) is True

    _write(tmp_path / "a.txt", "TAMPERED")
    assert verify_manifest(path) is False

    _write(tmp_path / "a.txt", "one")
    (tmp_path / "b.txt").unlink()
    assert verify_manifest(path) is False

    path.write_text("{not json", encoding="utf-8")
    assert verify_manifest(path) is False
    assert verify_manifest(tmp_path / "missing.json") is False


def test_verify_manifest_rejects_malformed_doc_and_entry_types(tmp_path: Path):
    _write(tmp_path / "a.txt", "one")
    path = write_manifest(tmp_path / "m.json", kind="run", metadata={}, files=["a.txt"], base_dir=tmp_path)

    # Non-dict top-level document.
    path.write_text("[1, 2, 3]", encoding="utf-8")
    assert verify_manifest(path) is False
    path.write_text('"just a string"', encoding="utf-8")
    assert verify_manifest(path) is False

    # Non-dict entries under files.
    path.write_text(
        json.dumps(
            {
                "kind": "run",
                "schema_version": MANIFEST_SCHEMA_VERSION,
                "metadata": {},
                "files": {"a.txt": "not-an-entry"},
            }
        ),
        encoding="utf-8",
    )
    assert verify_manifest(path) is False


def test_verify_manifest_rejects_wrong_schema_version(tmp_path: Path):
    _write(tmp_path / "a.txt", "one")
    path = write_manifest(tmp_path / "m.json", kind="run", metadata={}, files=["a.txt"], base_dir=tmp_path)
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc["schema_version"] = 999
    path.write_text(json.dumps(doc), encoding="utf-8")
    assert verify_manifest(path) is False


# ---------------------------------------------------------------------------
# stage context manager
# ---------------------------------------------------------------------------


def test_stage_runs_then_skips_on_matching_inputs_and_intact_outputs(tmp_path: Path):
    run_dir = tmp_path / "runs" / "r1"
    inp = _write(tmp_path / "input.jsonl", "row")
    out = run_dir / "out.txt"

    with stage(run_dir, "prepare", inputs=[inp], outputs=[out]) as should_run:
        assert should_run is True
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("done")

    with stage(run_dir, "prepare", inputs=[inp], outputs=[out]) as should_run:
        assert should_run is False

    state = json.loads((run_dir / "state.json").read_text(encoding="utf-8"))
    assert state["stages"]["prepare"]["status"] == "success"
    assert state["stages"]["prepare"]["duration_seconds"] >= 0.0
    assert state["stages"]["prepare"]["started_at"]
    assert state["stages"]["prepare"]["finished_at"]
    assert state["stages"]["prepare"]["inputs"][str(inp)] == sha256_file(inp)


def test_stage_input_fingerprints_keyed_by_full_path_so_basenames_cannot_collide(tmp_path: Path):
    run_dir = tmp_path / "run"
    inp_a = _write(tmp_path / "a" / "input.jsonl", "same")
    inp_b = _write(tmp_path / "b" / "input.jsonl", "same")
    out = run_dir / "out.txt"
    assert inp_a.name == inp_b.name

    with stage(run_dir, "s", inputs=[inp_a], outputs=[out]) as should_run:
        assert should_run is True
        out.write_text("v1")

    # Same basename and same content, different directory: the fingerprint
    # key changes, so the stage must rerun rather than skip on the old state.
    with stage(run_dir, "s", inputs=[inp_b], outputs=[out]) as should_run:
        assert should_run is True
        out.write_text("v2")

    state = json.loads((run_dir / "state.json").read_text(encoding="utf-8"))
    assert str(inp_b) in state["stages"]["s"]["inputs"]
    assert str(inp_a) not in state["stages"]["s"]["inputs"]


def test_stage_preserves_nested_relative_output_paths(tmp_path: Path):
    run_dir = tmp_path / "run"
    inp = _write(tmp_path / "input.jsonl", "v1")
    out = run_dir / "adapters" / "model.npz"

    with stage(run_dir, "s", inputs=[inp], outputs=[out]) as should_run:
        assert should_run is True
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("v1")

    with stage(run_dir, "s", inputs=[inp], outputs=[out]) as should_run:
        assert should_run is False

    state = json.loads((run_dir / "state.json").read_text(encoding="utf-8"))
    assert "adapters/model.npz" in state["stages"]["s"]["outputs"]


def test_stage_reruns_when_requested_output_set_differs_from_recorded(tmp_path: Path):
    run_dir = tmp_path / "run"
    inp = _write(tmp_path / "input.jsonl", "v1")
    out_a = run_dir / "a.txt"
    out_b = run_dir / "b.txt"

    with stage(run_dir, "s", inputs=[inp], outputs=[out_a, out_b]) as should_run:
        assert should_run is True
        out_a.write_text("a")
        out_b.write_text("b")

    # Identical inputs and both prior outputs intact, but only a subset is
    # requested now: the recorded outputs do not describe this request.
    with stage(run_dir, "s", inputs=[inp], outputs=[out_a]) as should_run:
        assert should_run is True
        out_a.write_text("a")

    state = json.loads((run_dir / "state.json").read_text(encoding="utf-8"))
    assert sorted(state["stages"]["s"]["outputs"]) == ["a.txt"]


def test_stage_reruns_when_input_changes(tmp_path: Path):
    run_dir = tmp_path / "run"
    inp = _write(tmp_path / "input.jsonl", "v1")
    out = run_dir / "out.txt"

    with stage(run_dir, "s", inputs=[inp], outputs=[out]) as should_run:
        assert should_run is True
        out.write_text("v1")

    _write(inp, "v2")
    with stage(run_dir, "s", inputs=[inp], outputs=[out]) as should_run:
        assert should_run is True
        out.write_text("v2")


def test_stage_reruns_when_output_missing_or_tampered(tmp_path: Path):
    run_dir = tmp_path / "run"
    inp = _write(tmp_path / "input.jsonl", "v1")
    out = run_dir / "out.txt"

    with stage(run_dir, "s", inputs=[inp], outputs=[out]) as should_run:
        assert should_run is True
        out.write_text("v1")

    out.unlink()
    with stage(run_dir, "s", inputs=[inp], outputs=[out]) as should_run:
        assert should_run is True
        out.write_text("v1")

    _write(out, "tampered")
    with stage(run_dir, "s", inputs=[inp], outputs=[out]) as should_run:
        assert should_run is True


def test_stage_marks_failure_on_exception_and_reraises(tmp_path: Path):
    run_dir = tmp_path / "run"
    inp = _write(tmp_path / "input.jsonl", "v1")
    out = run_dir / "out.txt"

    with pytest.raises(RuntimeError, match="boom"), stage(run_dir, "s", inputs=[inp], outputs=[out]) as should_run:
        assert should_run is True
        raise RuntimeError("boom")

    state = json.loads((run_dir / "state.json").read_text(encoding="utf-8"))
    assert state["stages"]["s"]["status"] == "failed"
    assert "boom" in state["stages"]["s"]["error"]

    # Retry after failure runs again and can succeed.
    with stage(run_dir, "s", inputs=[inp], outputs=[out]) as should_run:
        assert should_run is True
        out.write_text("ok")
    state = json.loads((run_dir / "state.json").read_text(encoding="utf-8"))
    assert state["stages"]["s"]["status"] == "success"


def test_stage_marks_failure_and_raises_when_output_not_produced(tmp_path: Path):
    run_dir = tmp_path / "run"
    inp = _write(tmp_path / "input.jsonl", "v1")
    out = run_dir / "out.txt"

    with pytest.raises(FileNotFoundError, match="out.txt"), stage(
        run_dir, "s", inputs=[inp], outputs=[out]
    ) as should_run:
        assert should_run is True
        # forgot to write the output

    state = json.loads((run_dir / "state.json").read_text(encoding="utf-8"))
    assert state["stages"]["s"]["status"] == "failed"
    assert "missing" in state["stages"]["s"]["error"].lower()


def test_resolve_latest_never_falls_back_to_ledger_for_non_success_status(monkeypatch, tmp_path: Path):
    proj = _make_project(monkeypatch, tmp_path)
    # A run explicitly marked 'running' must never be resolved as 'latest'
    # even if the ledger carries a passed entry for its id.
    _mk_run(proj, "20230101-running", {"status": "running"}, mtime=1_700_000_000.0)
    _mk_ledger(tmp_path, {"run_id": "20230101-running", "project": proj.name, "model_alias": "m", "passed": True})
    with pytest.raises(FileNotFoundError):
        proj.resolve_run_dir("latest")

    # Same for any other non-success status: only absent status uses the ledger.
    _mk_run(proj, "20230102-queued", {"status": "queued"}, mtime=1_700_000_001.0)
    _mk_ledger(
        tmp_path,
        {"run_id": "20230102-queued", "project": proj.name, "model_alias": "m", "passed": True},
    )
    with pytest.raises(FileNotFoundError):
        proj.resolve_run_dir("latest")


def test_stage_keeps_state_for_other_stages(tmp_path: Path):
    run_dir = tmp_path / "run"
    inp = _write(tmp_path / "input.jsonl", "v1")
    out_a = run_dir / "a.txt"
    out_b = run_dir / "b.txt"

    with stage(run_dir, "a", inputs=[inp], outputs=[out_a]) as should_run:
        assert should_run is True
        out_a.write_text("a")
    with stage(run_dir, "b", inputs=[inp], outputs=[out_b]) as should_run:
        assert should_run is True
        out_b.write_text("b")

    with stage(run_dir, "a", inputs=[inp], outputs=[out_a]) as should_run:
        assert should_run is False
    with stage(run_dir, "b", inputs=[inp], outputs=[out_b]) as should_run:
        assert should_run is False

    state = json.loads((run_dir / "state.json").read_text(encoding="utf-8"))
    assert set(state["stages"].keys()) == {"a", "b"}


# ---------------------------------------------------------------------------
# ProjectConfig.resolve_run_dir('latest')
# ---------------------------------------------------------------------------


def _mk_run(proj: ProjectConfig, run_id: str, meta: dict | None = None, mtime: float | None = None) -> Path:
    run_dir = proj.runs_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    payload = {"run_id": run_id, "project": proj.name, "model_alias": "m", **(meta or {})}
    (run_dir / "run.json").write_text(json.dumps(payload), encoding="utf-8")
    if mtime is not None:
        os.utime(run_dir, (mtime, mtime))
    return run_dir


def _mk_ledger(tmp_path: Path, *records: dict) -> None:
    ledger = tmp_path / "registry" / "runs.jsonl"
    ledger.parent.mkdir(parents=True, exist_ok=True)
    ledger.write_text(
        "".join(json.dumps(r) + "\n" for r in records), encoding="utf-8"
    )


def _successful_run(tmp_path: Path, proj: ProjectConfig, run_id: str, *, older: bool = False) -> Path:
    run_dir = _mk_run(proj, run_id, mtime=1_700_000_000.0 if older else None)
    _mk_ledger(
        tmp_path,
        {
            "run_id": run_id,
            "project": proj.name,
            "model_alias": "m",
            "passed": True,
        },
    )
    return run_dir


def test_resolve_latest_prefers_most_recent_successful_compatible_run(monkeypatch, tmp_path: Path):
    proj = _make_project(monkeypatch, tmp_path)
    older = _successful_run(tmp_path, proj, "20230101-101112-proj-m", older=True)
    newer = _successful_run(tmp_path, proj, "20230102-101112-proj-m")
    _mk_ledger(
        tmp_path,
        {"run_id": "20230101-101112-proj-m", "project": proj.name, "model_alias": "m", "passed": True},
        {"run_id": "20230102-101112-proj-m", "project": proj.name, "model_alias": "m", "passed": True},
    )
    # Touch newer last so mtime ordering also favors it.
    os.utime(newer, (time.time() + 10, time.time() + 10))
    assert proj.resolve_run_dir("latest") == newer
    # Older successful run still resolvable by explicit id.
    assert proj.resolve_run_dir("20230101-101112-proj-m") == older


def test_resolve_latest_excludes_failed_and_dry_and_incomplete_runs(monkeypatch, tmp_path: Path):
    proj = _make_project(monkeypatch, tmp_path)
    _mk_run(proj, "20230101-failed", {"status": "failed", "dry_run": False}, mtime=1_700_000_000.0)
    _mk_run(proj, "20230102-dry", {"status": "dry_run"}, mtime=1_700_000_003.0)
    _mk_run(
        proj,
        "20230103-incomplete",
        {"status": "success", "outputs": ["adapters/model.npz"], "dry_run": False},
        mtime=1_700_000_004.0,
    )
    good = _successful_run(tmp_path, proj, "20230104-good", older=True)
    _mk_ledger(
        tmp_path,
        {"run_id": "20230104-good", "project": proj.name, "model_alias": "m", "passed": True},
    )
    assert proj.resolve_run_dir("latest") == good

    # Incomplete run becomes eligible once its outputs exist.
    (proj.runs_dir / "20230103-incomplete" / "adapters").mkdir(parents=True, exist_ok=True)
    (proj.runs_dir / "20230103-incomplete" / "adapters" / "model.npz").write_bytes(b"x")
    _mk_ledger(
        tmp_path,
        {"run_id": "20230103-incomplete", "project": proj.name, "model_alias": "m", "passed": True},
        {"run_id": "20230104-good", "project": proj.name, "model_alias": "m", "passed": True},
    )
    assert proj.resolve_run_dir("latest") == proj.runs_dir / "20230103-incomplete"


def test_resolve_latest_excludes_failed_runs_even_if_ledger_missing(monkeypatch, tmp_path: Path):
    proj = _make_project(monkeypatch, tmp_path)
    _mk_run(proj, "20230101-only-failed", {"status": "failed"}, mtime=1_700_000_000.0)
    with pytest.raises(FileNotFoundError):
        proj.resolve_run_dir("latest")


def test_resolve_latest_excludes_runs_from_other_projects(monkeypatch, tmp_path: Path):
    proj = _make_project(monkeypatch, tmp_path)
    _mk_run(proj, "20230101-other", {"status": "success", "project": "other-project"}, mtime=1_700_000_000.0)
    good = _successful_run(tmp_path, proj, "20230102-mine")
    assert proj.resolve_run_dir("latest") == good


def test_resolve_latest_requires_ledger_success_for_historical_runs(monkeypatch, tmp_path: Path):
    proj = _make_project(monkeypatch, tmp_path)
    # Historical run.json without any status fields: eligible only via ledger.
    _mk_run(proj, "20230101-legacy", mtime=1_700_000_000.0)
    with pytest.raises(FileNotFoundError):
        proj.resolve_run_dir("latest")

    _mk_ledger(tmp_path, {"run_id": "20230101-legacy", "project": proj.name, "model_alias": "m", "passed": True})
    assert proj.resolve_run_dir("latest") == proj.runs_dir / "20230101-legacy"


def test_resolve_latest_no_runs_directory_raises(monkeypatch, tmp_path: Path):
    proj = _make_project(monkeypatch, tmp_path)
    with pytest.raises(FileNotFoundError):
        proj.resolve_run_dir("latest")


def test_resolve_explicit_run_id_still_works_and_ledger_untouched(monkeypatch, tmp_path: Path):
    proj = _make_project(monkeypatch, tmp_path)
    run_dir = _mk_run(proj, "explicit-run", {"status": "failed"})
    assert proj.resolve_run_dir("explicit-run") == run_dir
    with pytest.raises(FileNotFoundError):
        proj.resolve_run_dir("no-such-run")