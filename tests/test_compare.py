from __future__ import annotations

import copy

import pytest

from core.eval.compare import compare_results


def _case(id: str, category: str, expected: str, prediction: str, passed: bool, latency_ms: float | None = 10.0) -> dict:
    return {
        "id": id,
        "category": category,
        "expected": expected,
        "prediction": prediction,
        "passed": passed,
        "error": None,
        "latency_ms": latency_ms,
    }


def _result(
    benchmark_hash: str = "rev-1",
    model: str = "model-a",
    cases: list[dict] | None = None,
    metrics: dict | None = None,
) -> dict:
    if cases is None:
        cases = [
            _case("c1", "arithmetic", "4", "4", True),
            _case("c2", "arithmetic", "6", "5", False),
            _case("c3", "spelling", "cat", "cat", True),
            _case("c4", "spelling", "dog", "dog", True),
        ]
    return {"benchmark_hash": benchmark_hash, "model": model, "metrics": metrics or {}, "cases": cases}


def _pair(candidate_cases: list[dict] | None = None, metrics: dict | None = None) -> dict:
    return compare_results(
        {"baseline": _result(), "candidate": _result(model="model-b", cases=candidate_cases, metrics=metrics)},
        baseline="baseline",
    )


def test_baseline_and_candidate_rates_and_delta_pp():
    out = _pair()
    assert out["baseline"] == "baseline"
    assert out["benchmark_hash"] == "rev-1"
    assert out["seed"] == 42
    assert out["labels"]["baseline"]["pass_rate"] == pytest.approx(0.75)
    assert out["labels"]["candidate"]["pass_rate"] == pytest.approx(0.75)
    cmp = out["comparisons"]["candidate"]
    assert cmp["delta_pass_rate"] == pytest.approx(0.0)
    assert cmp["delta_pass_rate_pp"] == pytest.approx(0.0)
    assert cmp["wins"] == 0 and cmp["losses"] == 0 and cmp["ties"] == 4


def test_ids_paired_regardless_of_order():
    reordered = [
        _case("c4", "spelling", "dog", "dog", False),
        _case("c1", "arithmetic", "4", "4", True),
        _case("c3", "spelling", "cat", "cat", True),
        _case("c2", "arithmetic", "6", "7", True),
    ]
    cmp = _pair(candidate_cases=reordered)["comparisons"]["candidate"]
    # baseline: c1=T c2=F c3=T c4=T (3/4); candidate: c1=T c2=T c3=T c4=F (3/4)
    assert cmp["pass_rate"] == pytest.approx(0.75)
    assert cmp["wins"] == 1  # c2 flipped fail->pass
    assert cmp["losses"] == 1  # c4 flipped pass->fail
    assert cmp["ties"] == 2
    assert cmp["delta_pass_rate_pp"] == pytest.approx(0.0)


def test_paired_bootstrap_ci_is_deterministic_and_brackets_delta():
    candidate_cases = [
        _case("c1", "arithmetic", "4", "4", True),
        _case("c2", "arithmetic", "6", "5", True),  # win
        _case("c3", "spelling", "cat", "cat", False),  # loss
        _case("c4", "spelling", "dog", "dog", True),
    ]
    out_a = compare_results(
        {"baseline": _result(), "candidate": _result(model="m", cases=candidate_cases)}, baseline="baseline"
    )
    out_b = compare_results(
        {"baseline": _result(), "candidate": _result(model="m", cases=candidate_cases)}, baseline="baseline"
    )
    assert out_a == out_b  # same seed -> identical output
    cmp = out_a["comparisons"]["candidate"]
    lo, hi = cmp["ci95_pp"]
    assert lo <= hi
    assert lo <= cmp["delta_pass_rate_pp"] <= hi


def test_per_category_regression_deltas():
    # candidate regresses on arithmetic, improves on spelling
    candidate_cases = [
        _case("c1", "arithmetic", "4", "4", False),  # regression
        _case("c2", "arithmetic", "6", "5", False),
        _case("c3", "spelling", "cat", "cat", True),
        _case("c4", "spelling", "dog", "dog", True),
    ]
    cmp = _pair(candidate_cases=candidate_cases)["comparisons"]["candidate"]
    cats = cmp["categories"]
    assert cats["arithmetic"]["delta_pp"] == pytest.approx(-50.0)
    assert cats["spelling"]["delta_pp"] == pytest.approx(0.0)
    assert [r["category"] for r in cmp["regressions"]] == ["arithmetic"]
    assert cmp["regressions"][0]["delta_pp"] == pytest.approx(-50.0)
    assert cmp["regressions"][0]["baseline_pass_rate"] == pytest.approx(0.5)
    assert cmp["regressions"][0]["candidate_pass_rate"] == pytest.approx(0.0)


def test_latency_percentiles_ignore_null_latency():
    base_cases = [
        _case("c1", "arithmetic", "4", "4", True, latency_ms=10.0),
        _case("c2", "arithmetic", "6", "5", True, latency_ms=20.0),
        _case("c3", "spelling", "cat", "cat", True, latency_ms=30.0),
        _case("c4", "spelling", "dog", "dog", True, latency_ms=None),
    ]
    out = compare_results({"baseline": _result(cases=base_cases), "candidate": _result(cases=base_cases)}, baseline="baseline")
    lat = out["labels"]["baseline"]["latency_ms"]
    assert lat["p50"] == pytest.approx(20.0)
    # linear interpolation over sorted [10, 20, 30]: pos = 2 * 0.95 -> 20 + 10 * 0.9
    assert lat["p95"] == pytest.approx(29.0)
    # all-null latencies degrade to null
    out_null = compare_results(
        {"baseline": _result(cases=[_case("c1", "a", "x", "x", True, latency_ms=None)]),
         "candidate": _result(cases=[_case("c1", "a", "x", "x", True, latency_ms=None)])},
        baseline="baseline",
    )
    assert out_null["labels"]["baseline"]["latency_ms"] == {"p50": None, "p95": None}


def test_optional_cost_metrics_null_when_absent_passthrough_when_present():
    out = _pair()
    cmp = out["comparisons"]["candidate"]
    assert cmp["size_mb"] is None
    assert cmp["memory_mb"] is None
    assert cmp["training_cost"] is None
    assert cmp["throughput"] is None

    out2 = _pair(metrics={"size_mb": 123.5, "training_cost": 2.5})
    cmp2 = out2["comparisons"]["candidate"]
    assert cmp2["size_mb"] == pytest.approx(123.5)
    assert cmp2["training_cost"] == pytest.approx(2.5)
    assert cmp2["memory_mb"] is None


def test_single_seed_uncertainty_is_labelled():
    out = _pair()
    assert "single-seed" in out["uncertainty_note"]


def test_baseline_label_must_exist():
    with pytest.raises(ValueError, match="baseline"):
        compare_results({"a": _result(), "b": _result()}, baseline="missing")


def test_benchmark_hash_must_be_present_nonempty_and_matching():
    with pytest.raises(ValueError, match="benchmark_hash"):
        compare_results({"baseline": _result(benchmark_hash=""), "candidate": _result()}, baseline="baseline")
    with pytest.raises(ValueError, match="benchmark_hash"):
        compare_results(
            {"baseline": _result(benchmark_hash="rev-1"), "candidate": _result(benchmark_hash="rev-2")},
            baseline="baseline",
        )


def test_ids_must_be_unique_and_identical_across_labels():
    dup = _case("c1", "a", "x", "x", True)
    with pytest.raises(ValueError, match="duplicate"):
        compare_results(
            {"baseline": _result(cases=[_case("c1", "a", "x", "x", True), dup]),
             "candidate": _result(cases=[_case("c1", "a", "x", "x", True)])},
            baseline="baseline",
        )
    with pytest.raises(ValueError, match="id"):
        compare_results(
            {"baseline": _result(), "candidate": _result(cases=[_case("zz", "a", "x", "x", True)])},
            baseline="baseline",
        )


def test_categories_and_expected_must_be_consistent_across_labels():
    bad_cat = [_case("c1", "other", "4", "4", True)] + [
        _case(cid, cat, exp, "x", True) for cid, cat, exp in [("c2", "arithmetic", "6"), ("c3", "spelling", "cat"), ("c4", "spelling", "dog")]
    ]
    with pytest.raises(ValueError, match="category"):
        compare_results(
            {"baseline": _result(), "candidate": _result(cases=bad_cat)}, baseline="baseline"
        )
    bad_expected = [_case("c1", "arithmetic", "5", "4", True)] + [
        _case(cid, cat, exp, "x", True) for cid, cat, exp in [("c2", "arithmetic", "6"), ("c3", "spelling", "cat"), ("c4", "spelling", "dog")]
    ]
    with pytest.raises(ValueError, match="expected"):
        compare_results(
            {"baseline": _result(), "candidate": _result(cases=bad_expected)}, baseline="baseline"
        )


def test_passed_must_be_bool():
    bad = [_case("c1", "arithmetic", "4", "4", True)]
    bad[0]["passed"] = 1
    with pytest.raises(TypeError, match="passed"):
        compare_results({"baseline": _result(), "candidate": _result(cases=bad)}, baseline="baseline")


def test_cases_must_be_nonempty_and_shapes_validated():
    with pytest.raises(ValueError, match="cases"):
        compare_results({"baseline": _result(cases=[]), "candidate": _result(cases=[])}, baseline="baseline")
    bad = [_case("c1", "arithmetic", "4", "4", True)]
    del bad[0]["category"]
    with pytest.raises(ValueError, match="category"):
        compare_results({"baseline": _result(), "candidate": _result(cases=bad)}, baseline="baseline")


def test_multiple_candidate_labels_each_compared_to_baseline():
    out = compare_results(
        {
            "baseline": _result(),
            "cand-a": _result(model="a"),
            "cand-b": _result(model="b", cases=[_case("c1", "arithmetic", "4", "4", True)] + [
                _case("c2", "arithmetic", "6", "5", True), _case("c3", "spelling", "cat", "cat", True), _case("c4", "spelling", "dog", "dog", True),
            ]),
        },
        baseline="baseline",
        seed=7,
    )
    assert set(out["comparisons"]) == {"cand-a", "cand-b"}
    assert out["comparisons"]["cand-b"]["delta_pass_rate_pp"] == pytest.approx(25.0)
    assert out["seed"] == 7
    assert copy.deepcopy(out) == compare_results(
        {
            "baseline": _result(),
            "cand-a": _result(model="a"),
            "cand-b": _result(model="b", cases=[_case("c1", "arithmetic", "4", "4", True)] + [
                _case("c2", "arithmetic", "6", "5", True), _case("c3", "spelling", "cat", "cat", True), _case("c4", "spelling", "dog", "dog", True),
            ]),
        },
        baseline="baseline",
        seed=7,
    )