from __future__ import annotations

import pytest

from core.improve import MAX_BUDGET, plan_improvement, run_improvement


def _case(id: str, category: str, passed: bool) -> dict:
    return {"id": id, "category": category, "passed": passed}


def _eval_case(id: str, category: str, passed: bool, *, split: str = "validation") -> dict:
    return {"id": id, "category": category, "passed": passed, "split": split}


def _validation(*, source: str = "validation", split: str = "validation", model_dir: str = "models/parent") -> dict:
    return {
        "source": source,
        "split": split,
        "model_dir": model_dir,
        "cases": [
            _case("c1", "arithmetic", True),
            _case("c2", "arithmetic", False),
            _case("c3", "arithmetic", False),
            _case("c4", "spelling", True),
            _case("c5", "spelling", False),
            _case("c6", "unit_conversions", True),
        ],
    }


# --- plan_improvement: deterministic allocation from aggregate failure counts ---


def test_plan_allocates_budget_to_worst_categories_deterministically():
    plan = plan_improvement(_validation(), budget=100)
    # failures: arithmetic=2, spelling=1, unit_conversions=0; failed_total=3
    assert plan["failed_total"] == 3
    assert plan["planned_total"] == 100
    cats = plan["categories"]
    assert cats["arithmetic"]["total"] == 3
    assert cats["arithmetic"]["failed"] == 2
    assert cats["arithmetic"]["fail_rate"] == pytest.approx(2 / 3)
    # arithmetic gets budget*2/3 = 66 + 1 remainder share, spelling gets 33, conversions 0
    assert cats["arithmetic"]["planned"] == 67
    assert cats["spelling"]["planned"] == 33
    assert cats["unit_conversions"]["planned"] == 0
    assert plan["order"][0] == "arithmetic"


def test_plan_is_a_pure_function_of_aggregate_counts():
    shuffled = _validation()
    shuffled["cases"] = list(reversed(shuffled["cases"]))
    assert plan_improvement(shuffled, budget=50) == plan_improvement(_validation(), budget=50)


def test_plan_budget_zero_is_a_no_op():
    plan = plan_improvement(_validation(), budget=0)
    assert plan["planned_total"] == 0
    assert all(entry["planned"] == 0 for entry in plan["categories"].values())


def test_plan_all_passed_is_a_no_op():
    validation = _validation()
    validation["cases"] = [_case(c["id"], c["category"], True) for c in validation["cases"]]
    plan = plan_improvement(validation, budget=MAX_BUDGET)
    assert plan["failed_total"] == 0
    assert plan["planned_total"] == 0


def test_plan_budget_is_capped_at_1000():
    with pytest.raises(ValueError):
        plan_improvement(_validation(), budget=MAX_BUDGET + 1)
    with pytest.raises(ValueError):
        plan_improvement(_validation(), budget=-1)
    with pytest.raises(TypeError):
        plan_improvement(_validation(), budget="1000")
    assert plan_improvement(_validation(), budget=MAX_BUDGET)["planned_total"] == MAX_BUDGET


def test_plan_remainder_ties_break_deterministically_by_category_name():
    validation = _validation()
    validation["cases"] = [
        _case("c1", "zeta", False),
        _case("c2", "alpha", False),
        _case("c3", "mid", False),
    ]
    plan = plan_improvement(validation, budget=10)
    # each category has quota 10/3 = 3.33; the 1 leftover share goes to "alpha"
    assert plan["categories"]["alpha"]["planned"] == 4
    assert plan["categories"]["mid"]["planned"] == 3
    assert plan["categories"]["zeta"]["planned"] == 3
    assert plan["order"] == ["alpha", "mid", "zeta"]


# --- plan_improvement: source and schema rejection ---


@pytest.mark.parametrize("source", ["test", "final_benchmark", "benchmark", "", "holdout"])
def test_plan_rejects_non_validation_sources(source):
    with pytest.raises(ValueError):
        plan_improvement(_validation(source=source), budget=10)


def test_plan_rejects_missing_source():
    validation = _validation()
    del validation["source"]
    with pytest.raises(ValueError):
        plan_improvement(validation, budget=10)


def test_plan_rejects_missing_split():
    validation = _validation()
    del validation["split"]
    with pytest.raises(ValueError):
        plan_improvement(validation, budget=10)


@pytest.mark.parametrize("split", ["test", "heldout", "holdout", "benchmark", "train", "final"])
def test_plan_rejects_validation_source_paired_with_disallowed_split(split):
    with pytest.raises(ValueError):
        plan_improvement(_validation(split=split), budget=10)


@pytest.mark.parametrize("split", ["valid", "validation"])
def test_plan_accepts_valid_and_validation_splits(split):
    assert plan_improvement(_validation(split=split), budget=10)["planned_total"] == 10


def test_plan_rejects_missing_model_dir():
    validation = _validation()
    del validation["model_dir"]
    with pytest.raises(ValueError):
        plan_improvement(validation, budget=10)


@pytest.mark.parametrize(
    "cases,expected_error",
    [
        ([], ValueError),
        ("not-a-list", ValueError),
        # missing passed
        ([{"id": "c1", "category": "arithmetic"}], TypeError),
        # non-bool passed
        ([{"id": "c1", "category": "arithmetic", "passed": "yes"}], TypeError),
        # empty id
        ([{"id": "", "category": "arithmetic", "passed": True}], ValueError),
        # non-string id
        ([{"id": 7, "category": "arithmetic", "passed": True}], ValueError),
        # empty category
        ([{"id": "c1", "category": "", "passed": True}], ValueError),
        # duplicate ids
        ([{"id": "c1", "category": "a", "passed": True}, {"id": "c1", "category": "b", "passed": False}], ValueError),
    ],
)
def test_plan_rejects_malformed_cases(cases, expected_error):
    validation = _validation()
    validation["cases"] = cases
    with pytest.raises(expected_error):
        plan_improvement(validation, budget=10)


def test_plan_rejects_non_dict_report():
    with pytest.raises(TypeError):
        plan_improvement(["not", "a", "report"], budget=10)


# --- run_improvement: callback order, independence, no-overwrite, same-IDs delta ---


def test_run_calls_generate_train_evaluate_once_in_order():
    calls: list[str] = []
    validation = _validation()
    child = run_improvement(
        validation,
        budget=50,
        generate=lambda plan: (calls.append("generate"), [{"id": "g1", "messages": []}])[1],
        train=lambda parent, records: (calls.append("train"), "models/child")[1],
        evaluate=lambda child: (calls.append("evaluate"), [_eval_case(c["id"], c["category"], True) for c in validation["cases"]])[1],
    )
    assert calls == ["generate", "train", "evaluate"]
    assert child["generated"] == 1
    assert child["parent_model_dir"] == "models/parent"
    assert child["child_model_dir"] == "models/child"
    # all six baseline failures fixed -> pass rate 3/6 -> 6/6
    assert child["baseline_pass_rate"] == pytest.approx(0.5)
    assert child["improved_pass_rate"] == pytest.approx(1.0)
    assert child["delta_pass_rate_pp"] == pytest.approx(50.0)
    assert child["wins"] == 3 and child["losses"] == 0 and child["ties"] == 3


def test_run_reports_delta_on_same_validation_ids_regardless_of_order():
    validation = _validation()

    def evaluate(child: str):
        return [
            _eval_case("c6", "unit_conversions", False),
            _eval_case("c4", "spelling", True),
            _eval_case("c2", "arithmetic", True),
            _eval_case("c1", "arithmetic", True),
            _eval_case("c5", "spelling", False),
            _eval_case("c3", "arithmetic", False),
        ]

    out = run_improvement(validation, budget=10, generate=lambda plan: [{"id": "g1"}], train=lambda p, r: "models/child", evaluate=evaluate)
    # baseline passes: c1,c4,c6 (3/6); improved passes: c1,c2,c4 (3/6) -> delta 0
    assert out["delta_pass_rate_pp"] == pytest.approx(0.0)
    assert out["wins"] == 1  # c2 fail->pass
    assert out["losses"] == 1  # c6 pass->fail
    assert out["ties"] == 4
    assert out["categories"]["spelling"]["delta_pp"] == pytest.approx(0.0)
    assert out["categories"]["arithmetic"]["delta_pp"] == pytest.approx(100 / 3)
    # only unit_conversions regressed (c6 pass -> fail)
    assert [r["category"] for r in out["regressions"]] == ["unit_conversions"]


def test_run_no_op_skips_all_callbacks():
    calls: list[str] = []

    def record(name):
        calls.append(name)

    out = run_improvement(
        _validation(),
        budget=0,
        generate=lambda plan: record("generate") or [],
        train=lambda p, r: record("train") or "models/child",
        evaluate=lambda child: record("evaluate") or [],
    )
    assert calls == []
    assert out["plan"]["planned_total"] == 0
    assert out["improved_pass_rate"] is None
    assert out["delta_pass_rate_pp"] is None


def test_run_no_op_when_validation_already_all_passed():
    validation = _validation()
    validation["cases"] = [_case(c["id"], c["category"], True) for c in validation["cases"]]
    calls: list[str] = []
    out = run_improvement(
        validation,
        budget=100,
        generate=lambda plan: calls.append("generate") or [],
        train=lambda p, r: calls.append("train") or "models/child",
        evaluate=lambda child: calls.append("evaluate") or [],
    )
    assert calls == []
    assert out["plan"]["failed_total"] == 0


def test_run_train_child_must_not_overwrite_parent():
    with pytest.raises(ValueError):
        run_improvement(
            _validation(),
            budget=10,
            generate=lambda plan: [{"id": "g1"}],
            train=lambda p, r: "models/parent",
            evaluate=lambda child: [],
        )


def test_run_rejects_generated_data_that_reuses_validation_ids():
    with pytest.raises(ValueError):
        run_improvement(
            _validation(),
            budget=10,
            generate=lambda plan: [{"id": "c1"}],
            train=lambda p, r: "models/child",
            evaluate=lambda child: [],
        )


def test_run_rejects_empty_generated_data():
    with pytest.raises(ValueError):
        run_improvement(
            _validation(),
            budget=10,
            generate=lambda plan: [],
            train=lambda p, r: "models/child",
            evaluate=lambda child: [],
        )


def test_run_evaluate_must_score_exact_same_validation_ids():
    validation = _validation()
    ids = {c["id"] for c in validation["cases"]}
    with pytest.raises(ValueError):
        run_improvement(
            validation,
            budget=10,
            generate=lambda plan: [{"id": "g1"}],
            train=lambda p, r: "models/child",
            evaluate=lambda child: [_eval_case("c1", "arithmetic", True)],  # missing ids
        )
    with pytest.raises(ValueError):
        run_improvement(
            validation,
            budget=10,
            generate=lambda plan: [{"id": "g1"}],
            train=lambda p, r: "models/child",
            evaluate=lambda child: [_eval_case(cid, "arithmetic", True) for cid in ids | {"extra"}],
        )


def test_run_rejects_evaluated_case_category_differing_from_validation_case():
    validation = _validation()
    cases = validation["cases"]
    with pytest.raises(ValueError):
        run_improvement(
            validation,
            budget=10,
            generate=lambda plan: [{"id": "g1"}],
            train=lambda p, r: "models/child",
            evaluate=lambda child: [_eval_case(c["id"], "renamed", c["passed"]) for c in cases],
        )


def test_run_rejects_evaluated_case_split_differing_from_validation_split():
    validation = _validation(split="valid")
    cases = validation["cases"]
    with pytest.raises(ValueError):
        run_improvement(
            validation,
            budget=10,
            generate=lambda plan: [{"id": "g1"}],
            train=lambda p, r: "models/child",
            evaluate=lambda child: [
                {"id": c["id"], "category": c["category"], "passed": c["passed"], "split": "test"} for c in cases
            ],
        )


def test_run_rejects_evaluated_case_missing_split():
    validation = _validation()
    cases = validation["cases"]
    with pytest.raises(ValueError):
        run_improvement(
            validation,
            budget=10,
            generate=lambda plan: [{"id": "g1"}],
            train=lambda p, r: "models/child",
            evaluate=lambda child: [
                {"id": c["id"], "category": c["category"], "passed": c["passed"]} for c in cases
            ],
        )


def test_run_rejects_generated_records_over_budget_before_train():
    calls: list[str] = []

    def train(parent: str, records: list[dict]) -> str:
        calls.append("train")
        return "models/child"

    with pytest.raises(ValueError):
        run_improvement(
            _validation(),
            budget=2,
            generate=lambda plan: [{"id": "g1"}, {"id": "g2"}, {"id": "g3"}],
            train=train,
            evaluate=lambda child: calls.append("evaluate") or [],
        )
    assert calls == []


def test_run_accepts_generated_records_equal_to_budget():
    out = run_improvement(
        _validation(),
        budget=2,
        generate=lambda plan: [{"id": "g1"}, {"id": "g2"}],
        train=lambda p, r: "models/child",
        evaluate=lambda child: [_eval_case(c["id"], c["category"], True) for c in _validation()["cases"]],
    )
    assert out["generated"] == 2


def test_run_rejects_budget_above_cap_before_any_callback():
    calls: list[str] = []
    with pytest.raises(ValueError):
        run_improvement(
            _validation(),
            budget=MAX_BUDGET + 1,
            generate=lambda plan: calls.append("generate") or [],
            train=lambda p, r: calls.append("train") or "models/child",
            evaluate=lambda child: calls.append("evaluate") or [],
        )
    assert calls == []


def test_run_rejects_non_validation_source():
    with pytest.raises(ValueError):
        run_improvement(
            _validation(source="final_benchmark"),
            budget=10,
            generate=lambda plan: [{"id": "g1"}],
            train=lambda p, r: "models/child",
            evaluate=lambda child: [],
        )