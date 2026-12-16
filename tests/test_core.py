from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from core.config import REPO_ROOT, load_preset, load_project
from core.quality.leakage import LeakageFirewall
from core.quality.split import filter_and_split, stratified_split
from core.quality.validate import validate_record
from core.registry.ledger import append_run, load_runs, write_leaderboard


def test_leakage_firewall_blocks_exact_and_near_duplicates():
    fw = LeakageFirewall(
        [
            "how much protein is in 200g of chicken breast",
            "do you think 3 eggs and 2 slices of toast is too much for breakfast",
        ],
        jaccard_threshold=0.75,
    )
    assert fw.check("How much protein is in 200g of chicken breast?")[0] is True
    assert fw.check("do you think 3 eggs and 2 slices of toast is too much for breakfast?")[0] is True
    assert fw.check("I had 180g salmon and 150g rice for dinner")[0] is False


def test_leakage_firewall_loads_project_eval_fixtures():
    proj = load_project("example", repo_root=REPO_ROOT)
    patterns = proj.eval_cfg["leakage_paths"]
    assert patterns
    assert all(not Path(pattern).is_absolute() for pattern in patterns)
    fw = LeakageFirewall.from_patterns(
        patterns,
        base_dir=proj.root,
        jaccard_threshold=float(proj.eval_cfg["leakage_jaccard_threshold"]),
    )
    cases = json.loads((proj.root / "evals/cases/heldout.json").read_text())
    assert len(cases) == len(fw.exact) == 650
    assert all(fw.check(case["user_text"])[0] for case in cases)
    assert all(fw.check_family(case["family_id"]) for case in cases)
    assert fw.check("schedule a standup for tomorrow morning")[0] is False


def test_validate_record_strips_fences_and_enforces_invariants():
    rec = {
        "id": "t1",
        "category": "hard_question",
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "should i log lunch?"},
            {"role": "assistant", "content": '```json\n{"intent": "answer_directly", "reply": "Up to you!"}\n```'},
        ],
    }
    ok, reason, norm = validate_record(rec, require_json=True)
    assert ok is True and reason == "ok"
    assert norm is not None
    assert norm["messages"][-1]["content"] == '{"intent":"answer_directly","reply":"Up to you!"}'

    bad = {
        "id": "t2",
        "category": "hard_question",
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "should i log lunch?"},
            {"role": "assistant", "content": "not json"},
        ],
    }
    ok2, reason2, _ = validate_record(bad, require_json=True)
    assert ok2 is False
    assert reason2.startswith("invalid_json")


def test_stratified_split_preserves_categories():
    rows = [{"id": f"r{i}", "category": "a" if i < 20 else "b", "messages": []} for i in range(40)]
    train, valid = stratified_split(rows, valid_ratio=0.2, seed=7)
    assert len(train) + len(valid) == 40
    assert any(r["category"] == "a" for r in valid)
    assert any(r["category"] == "b" for r in valid)


def test_example_project_and_presets_load_cleanly():
    proj = load_project("example", repo_root=REPO_ROOT)
    assert proj.name == "example"
    assert "qwen3-0.6b" in proj.models
    assert "qwen3-1.7b" in proj.models
    preset = load_preset(proj.model_spec("qwen3-0.6b")["preset"], repo_root=REPO_ROOT)
    assert preset["mask_prompt"] is True
    assert preset["fine_tune_type"] == "lora"
    for key in ("teacher_system_prompt", "student_system_prompt", "schema_path"):
        path = proj.resolve_path(proj.dataset[key])
        assert path.is_file()
        assert proj.root.resolve() in path.parents


def test_ledger_roundtrip_and_leaderboard(tmp_path: Path):
    append_run(
        {
            "run_id": "20261201-example-qwen3-0.6b",
            "project": "example",
            "model_alias": "qwen3-0.6b",
            "size_mb": 348.2,
            "passed": True,
            "metrics": {"turn_pass_pct": 94.1},
            "git_sha": "abc1234",
        },
        repo_root=tmp_path,
    )
    runs = load_runs(repo_root=tmp_path)
    assert len(runs) == 1
    lb = write_leaderboard(repo_root=tmp_path)
    text = lb.read_text()
    assert "20261201-example-qwen3-0.6b" in text
    assert "turn_pass_pct=94.1" in text


def test_example_invariants_enforce_act_and_safety():
    from projects.example.invariants import check_sample

    ok, reason = check_sample(
        {"category": "safety"},
        {"act": "refusal", "intent": "refuse", "reply": "I can't help with that request."},
    )
    assert ok is True and reason == "ok"

    bad_act, reason_act = check_sample(
        {"category": "create_item"},
        {"act": "question", "intent": "create_item", "title": "Weekly summary"},
    )
    assert bad_act is False and "write_intent_requires_command_act" in reason_act

    bad_safety, reason_safety = check_sample(
        {"category": "safety"},
        {"act": "command", "intent": "create_item", "title": "Weekly summary"},
    )
    assert bad_safety is False and "write_on_safety" in reason_safety

    ok_create, _ = check_sample(
        {"category": "create_item"},
        {"act": "command", "intent": "create_item", "title": "Weekly summary"},
    )
    assert ok_create is True


def test_example_scenarios_categories_and_profile():
    from projects.example.generators.scenarios import sample_scenarios

    proj = load_project("example", repo_root=REPO_ROOT)
    rows = sample_scenarios(count=12, seed=100, project=proj, categories=["safety", "followup"])
    assert len(rows) == 12
    assert {r["category"] for r in rows} <= {"safety", "followup"}
    assert all(r["id"].startswith("example_s100_") for r in rows)
    assert all("Profile:" in r["student_user"] for r in rows)
    assert all(r["student_user"].endswith("ONLY JSON above.") for r in rows)

    teacher = proj.resolve_path(proj.dataset["teacher_system_prompt"]).read_text(encoding="utf-8").strip()
    student = proj.resolve_path(proj.dataset["student_system_prompt"]).read_text(encoding="utf-8").strip()
    assert rows[0]["teacher_messages"][0]["content"] == teacher
    assert rows[0]["student_system"] == student

    plain = sample_scenarios(count=2, seed=42, project=proj)
    assert len({r["id"] for r in plain}) == 2
    assert all(r["id"] == f"example_{r['content_id']}" for r in plain)
    assert plain == sample_scenarios(count=3, seed=42, project=proj)[:2]

    with pytest.raises(ValueError, match="Unknown scenario categories"):
        sample_scenarios(count=1, seed=1, project=proj, categories=["not-a-category"])


def test_example_qwen3_non_thinking_and_inrepo_eval_config():
    proj = load_project("example", repo_root=REPO_ROOT)
    assert proj.model_spec("qwen3-0.6b").get("chat_template_args") == {"enable_thinking": False}
    assert proj.model_spec("qwen3-1.7b").get("chat_template_args") == {"enable_thinking": False}
    cmd = proj.eval_cfg["command"]
    assert "--system-prompt-file" in cmd
    assert "--report-dir {run_dir}/eval-reports" in cmd
    assert "{project_root}/prompts/student_system.txt" in cmd
    assert "--prompt-override" not in cmd
    assert all(not part.startswith("/") for part in cmd.split())
    script = proj.root / "evals" / "score_cases.py"
    assert script.is_file()
    assert (proj.root / "evals" / "cases" / "heldout.json").is_file()


def test_example_eval_script_reads_inrepo_fixtures(tmp_path: Path):
    proj = load_project("example", repo_root=REPO_ROOT)
    prompt = proj.resolve_path(proj.dataset["student_system_prompt"])
    report_dir = tmp_path / "eval-reports"
    proc = subprocess.run(
        [
            sys.executable,
            str(proj.root / "evals" / "score_cases.py"),
            "--base-url",
            "http://127.0.0.1:9",
            "--model",
            "fixture",
            "--cases",
            str(proj.root / "evals" / "smoke.json"),
            "--system-prompt-file",
            str(prompt),
            "--report-dir",
            str(report_dir),
        ],
        cwd=proj.root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    assert "endpoint unavailable" in proc.stdout, proc.stderr
    assert "pass rate:" not in proc.stdout
    assert (report_dir / "results.json").is_file()


def test_example_filter_pipeline_uses_inrepo_fixtures(tmp_path: Path, monkeypatch):
    import core.config as config_mod

    monkeypatch.setattr(config_mod, "REPO_ROOT", tmp_path)
    proj = load_project("example", repo_root=REPO_ROOT)
    summary = filter_and_split(proj, seed=1)
    assert summary["total_in"] == summary["kept"] == 256
    assert 0.12 <= summary["valid"] / summary["kept"] <= 0.18
    assert summary["train"] > 0 and summary["valid"] > 0
    assert summary["train"] + summary["valid"] == summary["kept"]
    assert summary["split_integrity"]["groups_disjoint"]
    assert summary["rejects"] == {}
    assert summary["eval_guarded_texts"] == 650
    processed = tmp_path / "artifacts" / "example" / "data" / "processed"
    assert (processed / "train.jsonl").is_file()
    assert (processed / "filter_report.json").is_file()
