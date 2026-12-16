from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest

from core.config import ProjectConfig
from core.quality.imports import ImportRowError, import_dataset


def _raw_path(project: ProjectConfig) -> Path:
    return project.data_dir / "raw.jsonl"


def _raw_rows(project: ProjectConfig) -> list[dict]:
    return [json.loads(line) for line in _raw_path(project).read_text(encoding="utf-8").splitlines() if line.strip()]


@pytest.fixture
def project(tmp_path, monkeypatch) -> ProjectConfig:
    import core.config as config_mod

    monkeypatch.setattr(config_mod, "REPO_ROOT", tmp_path)
    root = tmp_path / "proj"
    root.mkdir(parents=True)
    return ProjectConfig(name="demo", root=root, raw={}, dataset={"require_json": False})


def test_csv_pair_import_normalizes_and_merges(project: ProjectConfig, tmp_path: Path):
    # existing synthetic record must survive the merge
    project.data_dir.mkdir(parents=True)
    _raw_path(project).write_text(
        json.dumps({"id": "demo_00000", "category": "general", "messages": [{"role": "user", "content": "old"}, {"role": "assistant", "content": "kept"}]}) + "\n",
        encoding="utf-8",
    )

    csv_path = tmp_path / "pairs.csv"
    csv_path.write_text(
        "input,output,category,system\n"
        'hi there,"hello!",greeting,be nice\n'
        'bye now,"goodbye!",farewell,\n',
        encoding="utf-8",
    )

    result = import_dataset(project, csv_path)
    assert result["format"] == "csv"
    assert result["rows"] == 2
    assert result["imported"] == 2
    assert result["duplicates"] == 0
    assert result["written"] is True

    rows = _raw_rows(project)
    assert len(rows) == 3  # existing synthetic record preserved
    assert rows[0]["id"] == "demo_00000"
    rec = rows[1]
    assert rec["messages"] == [
        {"role": "system", "content": "be nice"},
        {"role": "user", "content": "hi there"},
        {"role": "assistant", "content": "hello!"},
    ]
    assert rec["user_text"] == "hi there"
    assert rec["category"] == "greeting"
    assert rec["split"] == "train"
    assert rec["id"].startswith("demo_imp_")
    assert rec["meta"]["source"] == str(csv_path)
    assert rec["meta"]["format"] == "csv"

    # reimport must dedupe and not grow the file
    again = import_dataset(project, csv_path)
    assert again["imported"] == 0
    assert again["duplicates"] == 2
    assert again["written"] is False
    assert len(_raw_rows(project)) == 3


def test_jsonl_object_answers_canonicalized_and_attribution_preserved(tmp_path, monkeypatch):
    import core.config as config_mod

    monkeypatch.setattr(config_mod, "REPO_ROOT", tmp_path)
    root = tmp_path / "proj"
    root.mkdir(parents=True)
    (root / "schema.json").write_text(
        json.dumps({"type": "object", "required": ["reply"], "properties": {"reply": {"type": "string"}}}),
        encoding="utf-8",
    )
    proj = ProjectConfig(
        name="demo",
        root=root,
        raw={},
        dataset={"require_json": True, "schema_path": "schema.json"},
    )

    src = tmp_path / "answers.jsonl"
    src.write_text(
        json.dumps(
            {
                "prompt": "ping",
                "correction": {"reply": "pong", "tone": "calm"},
                "family_id": "fam-1",
                "conversation_id": "conv-1",
                "source_id": "src-1",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    result = import_dataset(proj, src, split="valid")
    assert result["imported"] == 1
    rec = _raw_rows(proj)[0]
    assert rec["messages"][-1]["content"] == '{"reply":"pong","tone":"calm"}'
    assert rec["family_id"] == "fam-1"
    assert rec["conversation_id"] == "conv-1"
    assert rec["source_id"] == "src-1"
    assert rec["split"] == "valid"


def test_jsonl_messages_multiturn_preserved(project: ProjectConfig, tmp_path: Path):
    src = tmp_path / "chats.jsonl"
    src.write_text(
        json.dumps(
            {
                "messages": [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": "first"},
                    {"role": "assistant", "content": "reply"},
                    {"role": "user", "content": "second"},
                    {"role": "assistant", "content": "final"},
                ],
                "difficulty": "hard",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    result = import_dataset(project, src)
    assert result["imported"] == 1
    rec = _raw_rows(project)[0]
    assert [m["role"] for m in rec["messages"]] == ["system", "user", "assistant", "user", "assistant"]
    assert rec["messages"][-1]["content"] == "final"
    assert rec["user_text"] == "second"  # last user turn
    assert rec["meta"]["difficulty"] == "hard"  # unknown keys are preserved without data loss


def test_preview_does_not_write_and_reports_limited_preview(project: ProjectConfig, tmp_path: Path):
    csv_path = tmp_path / "pairs.csv"
    csv_path.write_text('input,output\na,"one"\nb,"two"\nc,"three"\n', encoding="utf-8")

    result = import_dataset(project, csv_path, preview=True)
    assert result["written"] is False
    assert result["imported"] == 3
    assert len(result["preview"]) == 3
    assert all("messages" not in p for p in result["preview"])  # limited projection only
    assert not _raw_path(project).exists()

    committed = import_dataset(project, csv_path)
    assert committed["written"] is True
    assert len(_raw_rows(project)) == 3


def test_invalid_rows_raise_with_row_numbers_and_nothing_is_written(project: ProjectConfig, tmp_path: Path):
    project.data_dir.mkdir(parents=True)
    _raw_path(project).write_text(
        json.dumps({"id": "demo_00000", "messages": [{"role": "user", "content": "old"}, {"role": "assistant", "content": "kept"}]}) + "\n",
        encoding="utf-8",
    )

    src = tmp_path / "bad.csv"
    src.write_text(
        'input,output\n'
        'good one,"fine"\n'
        ',"has a value but no input"\n'
        'row with no output cell\n',
        encoding="utf-8",
    )

    with pytest.raises(ImportRowError) as excinfo:
        import_dataset(project, src)
    reasons = " ".join(e["reason"] for e in excinfo.value.errors)
    assert "empty input" in reasons
    assert "missing output" in reasons
    assert any(e["row"] == 2 for e in excinfo.value.errors)
    # all-or-nothing: only the pre-existing record remains
    rows = _raw_rows(project)
    assert len(rows) == 1
    assert rows[0]["id"] == "demo_00000"


def test_invalid_json_row_in_jsonl_is_reported(project: ProjectConfig, tmp_path: Path):
    src = tmp_path / "broken.jsonl"
    src.write_text('{"input": "a", "output": "b"}\nnot json\n', encoding="utf-8")

    with pytest.raises(ImportRowError) as excinfo:
        import_dataset(project, src)
    assert excinfo.value.errors[0]["row"] == 2
    assert "invalid_json" in excinfo.value.errors[0]["reason"]


def test_hf_format_requires_explicit_format_and_optional_datasets(project: ProjectConfig, monkeypatch):
    calls: list[str] = []

    def fake_load_dataset(name, *args, **kwargs):
        calls.append(name)
        return {"train": [{"input": "hey", "output": "hi"}]}

    fake = types.ModuleType("datasets")
    fake.load_dataset = fake_load_dataset
    monkeypatch.setitem(sys.modules, "datasets", fake)

    csv_path = project.root / "pairs.csv"
    csv_path.write_text('input,output\na,b\n', encoding="utf-8")
    # format='auto' on a real file never touches datasets
    assert import_dataset(project, csv_path)["imported"] == 1
    assert calls == []

    result = import_dataset(project, "some/dataset", format="hf")
    assert calls == ["some/dataset"]
    assert result["format"] == "hf"
    assert result["imported"] == 1
    rec = _raw_rows(project)[-1]
    assert rec["messages"] == [{"role": "user", "content": "hey"}, {"role": "assistant", "content": "hi"}]


def _install_fake_datasets(monkeypatch, splits: dict) -> None:
    fake = types.ModuleType("datasets")
    fake.load_dataset = lambda name, *args, **kwargs: dict(splits)
    monkeypatch.setitem(sys.modules, "datasets", fake)


def test_hf_missing_train_split_raises_actionable_error_and_writes_nothing(project: ProjectConfig, monkeypatch):
    # test-only dataset: the default split='train' must not silently fall back
    _install_fake_datasets(monkeypatch, {"test": [{"input": "hey", "output": "hi"}]})

    with pytest.raises(ValueError, match="no split 'train'") as excinfo:
        import_dataset(project, "some/dataset", format="hf")
    assert "test" in str(excinfo.value)  # available splits are listed
    assert not _raw_path(project).exists()  # nothing written on failure


def test_hf_missing_validation_split_raises_without_train_fallback(project: ProjectConfig, monkeypatch):
    _install_fake_datasets(monkeypatch, {"train": [{"input": "hey", "output": "hi"}]})

    with pytest.raises(ValueError, match="no split 'validation'"):
        import_dataset(project, "some/dataset", format="hf", split="validation")
    assert not _raw_path(project).exists()  # nothing written on failure


def test_hf_explicit_matching_split_is_used_exactly(project: ProjectConfig, monkeypatch):
    _install_fake_datasets(monkeypatch, {"train": [{"input": "no", "output": "pe"}], "test": [{"input": "hey", "output": "hi"}]})

    result = import_dataset(project, "some/dataset", format="hf", split="test")
    assert result["split"] == "test"
    assert result["imported"] == 1
    rec = _raw_rows(project)[0]
    assert rec["split"] == "test"
    assert rec["messages"] == [{"role": "user", "content": "hey"}, {"role": "assistant", "content": "hi"}]


def test_hf_non_object_row_raises_type_error(project: ProjectConfig, monkeypatch):
    _install_fake_datasets(monkeypatch, {"train": ["just a string"]})

    with pytest.raises(TypeError, match="non-object row"):
        import_dataset(project, "some/dataset", format="hf")
    assert not _raw_path(project).exists()


def test_hf_format_without_datasets_raises_clear_error(project: ProjectConfig, monkeypatch):
    monkeypatch.setitem(sys.modules, "datasets", None)  # simulate missing optional dependency
    with pytest.raises(ImportError, match="datasets"):
        import_dataset(project, "some/dataset", format="hf")


def test_unknown_format_and_missing_source_rejected(project: ProjectConfig, tmp_path: Path):
    with pytest.raises(ValueError, match="format"):
        import_dataset(project, tmp_path / "x.dat", format="parquet")
    with pytest.raises(FileNotFoundError):
        import_dataset(project, tmp_path / "missing.csv")