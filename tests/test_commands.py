import json

import pytest

from core.cli import main


def test_quickstart_plan(capsys):
    assert main(["quickstart", "--dry-run"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["preset"] == "quickstart"
    assert "generate" not in plan["stages"]
    assert plan["model"] == "qwen3-0.6b"


def test_quickstart_dashboard_project():
    from core.config import load_project
    from core.registry.server import _list_projects

    project = load_project("example-quickstart")
    assert project.root.name == "example"
    assert project.name == "example-quickstart"
    assert project.name in _list_projects(project.root.parent.parent)


def test_doctor(capsys):
    assert main(["doctor"]) == 0
    assert "hardware" in json.loads(capsys.readouterr().out)


def test_import_preview(tmp_path, capsys):
    path = tmp_path / "sample.jsonl"
    path.write_text(
        json.dumps(
            {"input": "Say hello", "output": {"act": "chat", "intent": "answer", "reply": "hello"}}
        )
    )
    assert main(["import", str(path), "--preview"]) == 0
    assert "hello" in capsys.readouterr().out


def test_demo(capsys):
    assert main(["demo"]) == 0
    assert "fixture" in capsys.readouterr().out.lower()


def test_peft_plan(capsys):
    assert (
        main(
            [
                "train",
                "--project",
                "example",
                "--model",
                "org/large-model",
                "--backend",
                "peft",
                "--dry-run",
            ]
        )
        == 0
    )
    assert "org/large-model" in capsys.readouterr().out


def test_gateway_eval_requires_mapping(tmp_path, monkeypatch):
    from core import config
    from core.eval.runner import run_eval

    monkeypatch.setattr(config, "REPO_ROOT", tmp_path)
    project = config.load_project("example")
    run = project.runs_dir / "sample"
    run.mkdir(parents=True)
    (run / "run.json").write_text(json.dumps({"run_id": "sample", "fused_model_dir": str(run)}))
    with pytest.raises(ValueError, match="gateway"):
        run_eval(project, "sample", gateway_model="")


def test_compare_needs_results():
    with pytest.raises(SystemExit):
        main(["compare"])
