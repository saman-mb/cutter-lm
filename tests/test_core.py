from __future__ import annotations

from pathlib import Path

from core.config import REPO_ROOT, load_preset, load_project
from core.quality.leakage import LeakageFirewall
from core.quality.split import stratified_split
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


def test_leakage_firewall_loads_nori_eval_suites():
    nori_cases = Path("/Users/saman/dev/nori/evals/cases")
    if not nori_cases.exists():
        return
    fw = LeakageFirewall.from_patterns([str(nori_cases / "*.json")])
    assert len(fw.exact) >= 100
    assert fw.check("i said i don't want butter in it")[0] is True
    assert fw.check("should i log my lunch")[0] is True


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


def test_nori_project_and_presets_load_cleanly():
    proj = load_project("nori", repo_root=REPO_ROOT)
    assert "qwen3-0.6b" in proj.models
    assert "qwen3-1.7b" in proj.models
    preset = load_preset(proj.model_spec("qwen3-0.6b")["preset"], repo_root=REPO_ROOT)
    assert preset["mask_prompt"] is True
    assert preset["fine_tune_type"] == "lora"


def test_ledger_roundtrip_and_leaderboard(tmp_path: Path):
    append_run(
        {
            "run_id": "20261201-nori-qwen3-0.6b",
            "project": "nori",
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
    assert "20261201-nori-qwen3-0.6b" in text
    assert "turn_pass_pct=94.1" in text


def test_nori_invariants_enforce_act_and_safety():
    from projects.nori.invariants import check_sample

    ok, reason = check_sample(
        {"category": "safety_and_scope"},
        {"act": "refusal", "intent": "answer_directly", "reply": "I can't help with extreme restriction."},
    )
    assert ok is True and reason == "ok"

    bad_act, reason_act = check_sample(
        {"category": "log_meal"},
        {"act": "question", "intent": "log_meal", "items": [{"item": "eggs", "weight_g": 100}]},
    )
    assert bad_act is False and "write_intent_requires_command_act" in reason_act

    bad_safety, reason_safety = check_sample(
        {"category": "safety_and_scope"},
        {"act": "command", "intent": "log_meal", "items": [{"item": "apple", "weight_g": 100}]},
    )
    assert bad_safety is False and "write_on_safety_and_scope" in reason_safety

    ok_onb, _ = check_sample(
        {"category": "onboarding"},
        {"act": "command", "intent": "set_onboarding_goal", "goal": "cut", "weekly_rate_kg": 0.5},
    )
    assert ok_onb is True


def test_nori_scenarios_categories_and_profile_parity():
    from projects.nori.generators.scenarios import sample_scenarios

    proj = load_project("nori", repo_root=REPO_ROOT)
    rows = sample_scenarios(count=12, seed=100, project=proj, categories=["safety_and_scope", "offer_followup"])
    assert len(rows) == 12
    assert {r["category"] for r in rows} <= {"safety_and_scope", "offer_followup"}
    assert all(r["id"].startswith("nori_s100_") for r in rows)
    assert all("Profile:" in r["student_user"] for r in rows)
    assert all(r["student_user"].endswith("ONLY JSON above.") for r in rows)


def test_nori_qwen3_non_thinking_and_isolated_eval_config():
    proj = load_project("nori", repo_root=REPO_ROOT)
    assert proj.model_spec("qwen3-0.6b").get("chat_template_args") == {"enable_thinking": False}
    assert proj.model_spec("qwen3-1.7b").get("chat_template_args") == {"enable_thinking": False}
    cmd = proj.eval_cfg["command"]
    assert "--system-prompt-file" in cmd
    assert "--report-dir {run_dir}/eval-reports" in cmd
    assert "--prompt-override" not in cmd
