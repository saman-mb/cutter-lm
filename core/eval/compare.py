"""Paired comparison of labelled benchmark results with bootstrap confidence intervals.

`compare_results` validates that each labelled run scored the same benchmark revision
(non-empty, identical `benchmark_hash`) over an identical set of unique case IDs, pairs
cases by ID regardless of order, and reports observed pass rates, absolute
percentage-point change with a deterministic paired-bootstrap 95% CI, wins/losses,
per-category regression deltas, latency percentiles, and optional cost metrics.
"""

from __future__ import annotations

import math
import random
from typing import Any

# Number of paired bootstrap resamples used for the 95% CI of the pass-rate delta.
_BOOTSTRAP_SAMPLES = 2000

# Optional per-run cost/scale metrics surfaced in comparisons (null when absent).
_OPTIONAL_METRIC_KEYS = ("size_mb", "memory_mb", "training_cost", "throughput")


def _percentile(sorted_values: list[float], q: float) -> float:
    """Linear-interpolation percentile over an ascending-sorted list (q in [0, 1])."""
    if not sorted_values:
        raise ValueError("percentile of empty list")
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    pos = (len(sorted_values) - 1) * q
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(sorted_values[lo])
    frac = pos - lo
    return float(sorted_values[lo]) + (float(sorted_values[hi]) - float(sorted_values[lo])) * frac


def _latency_summary(cases: list[dict]) -> dict[str, float | None]:
    latencies = sorted(float(c["latency_ms"]) for c in cases if c.get("latency_ms") is not None)
    if not latencies:
        return {"p50": None, "p95": None}
    return {"p50": _percentile(latencies, 0.50), "p95": _percentile(latencies, 0.95)}


def _validate_case(label: str, case: Any) -> None:
    where = f"{label}: case"
    if not isinstance(case, dict):
        raise TypeError(f"{where} must be an object")
    for key in ("id", "category", "expected", "prediction", "passed"):
        if key not in case:
            raise ValueError(f"{where} missing required key '{key}'")
    cid = case["id"]
    if not isinstance(cid, str) or not cid:
        raise ValueError(f"{where} id must be a non-empty string")
    if not isinstance(case["category"], str) or not case["category"]:
        raise ValueError(f"{where} ({cid}): category must be a non-empty string")
    if not isinstance(case["passed"], bool):
        raise TypeError(f"{where} ({cid}): passed must be a bool")
    latency = case.get("latency_ms")
    if latency is not None and (isinstance(latency, bool) or not isinstance(latency, (int, float))):
        raise TypeError(f"{where} ({cid}): latency_ms must be a number or null")


def _validate_result(label: str, result: Any) -> None:
    if not isinstance(result, dict):
        raise TypeError(f"{label}: result must be an object")
    for key in ("benchmark_hash", "model", "metrics", "cases"):
        if key not in result:
            raise ValueError(f"{label}: missing required key '{key}'")
    if not isinstance(result["benchmark_hash"], str) or not result["benchmark_hash"]:
        raise ValueError(f"{label}: benchmark_hash must be a non-empty string")
    if not isinstance(result["model"], str) or not result["model"]:
        raise ValueError(f"{label}: model must be a non-empty string")
    if not isinstance(result["metrics"], dict):
        raise TypeError(f"{label}: metrics must be an object")
    cases = result["cases"]
    if not isinstance(cases, list) or not cases:
        raise ValueError(f"{label}: cases must be a non-empty list")
    seen: set[str] = set()
    for case in cases:
        _validate_case(label, case)
        if case["id"] in seen:
            raise ValueError(f"{label}: duplicate case id '{case['id']}'")
        seen.add(case["id"])


def _validate_alignment(baseline_label: str, baseline_cases: list[dict], results: dict[str, dict]) -> dict[str, list[dict]]:
    """Check benchmark revision match and exact, consistent ID/category/expected pairing."""
    baseline_hash = results[baseline_label]["benchmark_hash"]
    paired: dict[str, list[dict]] = {}
    baseline_by_id = {c["id"]: c for c in baseline_cases}
    for label, result in results.items():
        if label == baseline_label:
            paired[label] = list(baseline_cases)
            continue
        if result["benchmark_hash"] != baseline_hash:
            raise ValueError(
                f"{label}: benchmark_hash '{result['benchmark_hash']}' does not match baseline "
                f"revision '{baseline_hash}'"
            )
        ids = {c["id"] for c in result["cases"]}
        if ids != set(baseline_by_id):
            missing = sorted(set(baseline_by_id) - ids)
            extra = sorted(ids - set(baseline_by_id))
            raise ValueError(
                f"{label}: case ids must exactly match baseline ids "
                f"(missing={missing}, extra={extra})"
            )
        by_id: dict[str, dict] = {}
        for case in result["cases"]:
            base = baseline_by_id[case["id"]]
            if case["category"] != base["category"]:
                raise ValueError(
                    f"{label}: case '{case['id']}' category '{case['category']}' does not match "
                    f"baseline category '{base['category']}'"
                )
            if case["expected"] != base["expected"]:
                raise ValueError(
                    f"{label}: case '{case['id']}' expected value does not match baseline expected value"
                )
            by_id[case["id"]] = case
        paired[label] = [by_id[cid] for cid in baseline_by_id]
    return paired


def _pass_rate(cases: list[dict]) -> float:
    return sum(1 for c in cases if c["passed"]) / len(cases)


def _paired_bootstrap_ci_pp(
    baseline_cases: list[dict], candidate_cases: list[dict], rng: random.Random, n_cases: int
) -> tuple[float, float]:
    """95% CI (percentage points) of the pass-rate delta via paired case resampling."""
    deltas: list[float] = []
    n = n_cases
    for _ in range(_BOOTSTRAP_SAMPLES):
        idxs = [rng.randrange(n) for _ in range(n)]
        b_pass = sum(int(baseline_cases[i]["passed"]) for i in idxs) / n
        c_pass = sum(int(candidate_cases[i]["passed"]) for i in idxs) / n
        deltas.append((c_pass - b_pass) * 100.0)
    deltas.sort()
    return _percentile(deltas, 0.025), _percentile(deltas, 0.975)


def _category_deltas(
    baseline_cases: list[dict], candidate_cases: list[dict]
) -> tuple[dict[str, dict], list[dict]]:
    categories: dict[str, dict] = {}
    regressions: list[dict] = []
    all_cats = sorted({c["category"] for c in baseline_cases})
    for cat in all_cats:
        base = [c for c in baseline_cases if c["category"] == cat]
        cand = [c for c in candidate_cases if c["category"] == cat]
        base_rate = _pass_rate(base)
        cand_rate = _pass_rate(cand)
        delta_pp = (cand_rate - base_rate) * 100.0
        entry = {
            "n_cases": len(base),
            "baseline_pass_rate": base_rate,
            "candidate_pass_rate": cand_rate,
            "delta_pp": delta_pp,
        }
        categories[cat] = entry
        if delta_pp < 0:
            regressions.append({"category": cat, **entry})
    return categories, regressions


def compare_results(results: dict[str, dict], *, baseline: str, seed: int = 42) -> dict:
    """Compare labelled benchmark results against a baseline label.

    `results` maps label -> {benchmark_hash, model, metrics, cases}, where each case is
    {id, category, expected, prediction, passed, error, latency_ms}. All labels must cover
    the same benchmark revision (identical non-empty `benchmark_hash`) and the exact same
    set of unique case IDs with consistent category/expected per ID; `passed` must be a bool.

    Returns a dict keyed by `baseline`, `benchmark_hash`, `seed`, `uncertainty_note`,
    `labels` (per-label pass_rate/n_cases/latency_ms), and `comparisons` (per non-baseline
    label: pass_rate, delta_pass_rate, delta_pass_rate_pp, ci95_pp, wins/losses/ties,
    categories, regressions, latency_ms p50/p95, and optional size_mb/memory_mb/
    training_cost/throughput which are null when absent from the run's metrics).
    """
    if not isinstance(results, dict) or not results:
        raise ValueError("results must be a non-empty mapping of label -> result")
    if baseline not in results:
        raise ValueError(f"baseline label '{baseline}' not found in results")
    for label, result in results.items():
        _validate_result(label, result)

    paired = _validate_alignment(baseline, results[baseline]["cases"], results)
    rng = random.Random(seed)

    labels_out: dict[str, dict] = {}
    for label, cases in paired.items():
        labels_out[label] = {
            "model": results[label]["model"],
            "benchmark_hash": results[label]["benchmark_hash"],
            "pass_rate": _pass_rate(cases),
            "n_cases": len(cases),
            "latency_ms": _latency_summary(cases),
        }

    baseline_cases = paired[baseline]
    baseline_rate = _pass_rate(baseline_cases)
    n_cases = len(baseline_cases)

    comparisons: dict[str, dict] = {}
    for label in results:
        if label == baseline:
            continue
        cand_cases = paired[label]
        cand_rate = _pass_rate(cand_cases)
        delta = cand_rate - baseline_rate
        ci_lo, ci_hi = _paired_bootstrap_ci_pp(baseline_cases, cand_cases, rng, n_cases)
        wins = sum(1 for b, c in zip(baseline_cases, cand_cases) if not b["passed"] and c["passed"])
        losses = sum(1 for b, c in zip(baseline_cases, cand_cases) if b["passed"] and not c["passed"])
        categories, regressions = _category_deltas(baseline_cases, cand_cases)
        metrics = results[label]["metrics"]
        comparisons[label] = {
            "model": results[label]["model"],
            "pass_rate": cand_rate,
            "n_cases": n_cases,
            "delta_pass_rate": delta,
            "delta_pass_rate_pp": delta * 100.0,
            "ci95_pp": [ci_lo, ci_hi],
            "wins": wins,
            "losses": losses,
            "ties": n_cases - wins - losses,
            "categories": categories,
            "regressions": regressions,
            "latency_ms": _latency_summary(cand_cases),
            **{key: metrics.get(key) for key in _OPTIONAL_METRIC_KEYS},
        }

    return {
        "baseline": baseline,
        "benchmark_hash": results[baseline]["benchmark_hash"],
        "seed": seed,
        "uncertainty_note": (
            "single-seed run per label; the paired bootstrap CI reflects case resampling only "
            "and does not capture run-to-run (seed) variance"
        ),
        "labels": labels_out,
        "comparisons": comparisons,
    }