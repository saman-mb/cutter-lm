"""Bounded validation-only improvement planning.

`plan_improvement` turns a validation report into a deterministic, budget-bounded
allocation of improvement samples across the worst per-category failure counts.
Allocation uses only aggregate counts (per-category totals/failures), never
individual case contents, and is fully reproducible: quotas are computed with
integer largest-remainder and ties break by category name.

`run_improvement` drives one bounded improvement round via callbacks in the fixed
order generate -> train -> evaluate. It enforces that generated data is independent
new material (ids must not collide with validation ids), that the trained child model
dir never overwrites the parent model dir, and that the post-improvement evaluation
scores the exact same validation case IDs so the reported delta is paired. Final
benchmark/test sets are never consulted: the only accepted report source is a
validation split.

Validation report schema (the only accepted shape):
{
  "source": "validation",            # exactly "validation"; test/benchmark rejected
  "split": "validation",             # non-empty split label
  "model_dir": "<parent model dir>", # non-empty; the child train must differ from it
  "cases": [                         # non-empty list, unique non-empty string ids
      {"id": str, "category": str, "passed": bool}, ...
  ],
}
"""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any

# Hard ceiling on improvement samples per round; larger budgets are rejected.
MAX_BUDGET = 1000

# The only report source allowed to steer an improvement round.
_ALLOWED_SOURCE = "validation"


def _validate_budget(budget: Any) -> None:
    if isinstance(budget, bool) or not isinstance(budget, int):
        raise TypeError(f"budget must be an int, got {type(budget).__name__}")
    if not 0 <= budget <= MAX_BUDGET:
        raise ValueError(f"budget must be within [0, {MAX_BUDGET}], got {budget}")


def _validate_report(validation: Any) -> list[dict[str, Any]]:
    """Validate a report and return its cases; only a validation split is accepted."""
    if not isinstance(validation, dict):
        raise TypeError(f"validation report must be an object, got {type(validation).__name__}")
    source = validation.get("source")
    if source != _ALLOWED_SOURCE:
        raise ValueError(
            f"improvement planning accepts only source '{_ALLOWED_SOURCE}'; got {source!r} "
            "(final benchmark/test sources are never allowed)"
        )
    split = validation.get("split")
    if not isinstance(split, str) or not split:
        raise ValueError("validation report must include a non-empty 'split'")
    model_dir = validation.get("model_dir")
    if not isinstance(model_dir, str) or not model_dir:
        raise ValueError("validation report must include a non-empty 'model_dir'")
    cases = validation.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("validation report must include a non-empty 'cases' list")
    seen: set[str] = set()
    for case in cases:
        where = "validation report: case"
        if not isinstance(case, dict):
            raise TypeError(f"{where} must be an object")
        cid = case.get("id")
        if not isinstance(cid, str) or not cid:
            raise ValueError(f"{where} id must be a non-empty string")
        if cid in seen:
            raise ValueError(f"{where}: duplicate case id '{cid}'")
        seen.add(cid)
        category = case.get("category")
        if not isinstance(category, str) or not category:
            raise ValueError(f"{where} ({cid}): category must be a non-empty string")
        if not isinstance(case.get("passed"), bool):
            raise TypeError(f"{where} ({cid}): passed must be a bool")
    return cases


def _category_counts(cases: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    """Aggregate cases into per-category {total, failed} counts (allocation input)."""
    counts: dict[str, dict[str, int]] = {}
    for case in cases:
        entry = counts.setdefault(case["category"], {"total": 0, "failed": 0})
        entry["total"] += 1
        if not case["passed"]:
            entry["failed"] += 1
    return counts


def plan_improvement(validation: dict[str, Any], *, budget: int = MAX_BUDGET) -> dict[str, Any]:
    """Allocate `budget` improvement samples across worst categories, deterministically.

    Quotas are the integer largest-remainder split of `budget` proportional to each
    category's failure count; leftover shares go to the largest remainders, ties break
    by category name. A budget of 0 or a report with no failures is a no-op plan.
    """
    _validate_budget(budget)
    cases = _validate_report(validation)
    counts = _category_counts(cases)
    failed_total = sum(entry["failed"] for entry in counts.values())

    # Worst first: most failures, then category name for determinism.
    order = sorted(counts, key=lambda cat: (-counts[cat]["failed"], cat))

    planned = {cat: 0 for cat in counts}
    if budget > 0 and failed_total > 0:
        for cat in order:
            planned[cat] = budget * counts[cat]["failed"] // failed_total
        leftover = budget - sum(planned.values())
        by_remainder = sorted(order, key=lambda cat: (-(budget * counts[cat]["failed"] % failed_total), cat))
        for cat in by_remainder:
            if leftover == 0:
                break
            planned[cat] += 1
            leftover -= 1

    return {
        "budget": budget,
        "failed_total": failed_total,
        "planned_total": sum(planned.values()),
        "order": order,
        "categories": {
            cat: {
                "total": counts[cat]["total"],
                "failed": counts[cat]["failed"],
                "fail_rate": counts[cat]["failed"] / counts[cat]["total"],
                "planned": planned[cat],
            }
            for cat in order
        },
    }


def _validate_generated(records: Any, validation_ids: set[str]) -> int:
    if not isinstance(records, list) or not records:
        raise ValueError("generate must return a non-empty list of new records")
    seen: set[str] = set()
    for record in records:
        if not isinstance(record, dict):
            raise TypeError("generated record must be an object")
        rid = record.get("id")
        if not isinstance(rid, str) or not rid:
            raise ValueError("generated record id must be a non-empty string")
        if rid in seen:
            raise ValueError(f"duplicate generated record id '{rid}'")
        seen.add(rid)
        if rid in validation_ids:
            raise ValueError(
                f"generated record '{rid}' reuses a validation case id; improvement data must be independent"
            )
    return len(records)


def _validate_evaluation(cases: Any, validation_ids: set[str]) -> dict[str, dict[str, Any]]:
    """Post-improvement evaluation must score exactly the same validation IDs (paired delta)."""
    if not isinstance(cases, list) or not cases:
        raise ValueError("evaluate must return a non-empty list of scored cases")
    by_id: dict[str, dict[str, Any]] = {}
    for case in cases:
        if not isinstance(case, dict):
            raise TypeError("evaluated case must be an object")
        cid = case.get("id")
        if not isinstance(cid, str) or not cid:
            raise ValueError("evaluated case id must be a non-empty string")
        if not isinstance(case.get("passed"), bool):
            raise TypeError(f"evaluated case '{cid}': passed must be a bool")
        if cid in by_id:
            raise ValueError(f"duplicate evaluated case id '{cid}'")
        by_id[cid] = case
    if set(by_id) != validation_ids:
        missing = sorted(validation_ids - set(by_id))
        extra = sorted(set(by_id) - validation_ids)
        raise ValueError(
            f"evaluate must score the exact validation case ids (missing={missing}, extra={extra}); "
            "no final benchmark/test feedback is permitted"
        )
    return by_id


def _paired_delta(cases: list[dict[str, Any]], improved_by_id: dict[str, dict[str, Any]]) -> dict[str, Any]:
    wins = losses = 0
    per_cat: dict[str, dict[str, int]] = {}
    for case in cases:
        entry = per_cat.setdefault(case["category"], {"n_cases": 0, "baseline": 0, "improved": 0})
        entry["n_cases"] += 1
        entry["baseline"] += int(case["passed"])
        improved_passed = improved_by_id[case["id"]]["passed"]
        entry["improved"] += int(improved_passed)
        if improved_passed and not case["passed"]:
            wins += 1
        elif case["passed"] and not improved_passed:
            losses += 1

    categories: dict[str, dict[str, Any]] = {}
    regressions: list[dict[str, Any]] = []
    for cat in sorted(per_cat):
        entry = per_cat[cat]
        row = {
            "n_cases": entry["n_cases"],
            "baseline_pass_rate": entry["baseline"] / entry["n_cases"],
            "improved_pass_rate": entry["improved"] / entry["n_cases"],
            "delta_pp": (entry["improved"] - entry["baseline"]) / entry["n_cases"] * 100.0,
        }
        categories[cat] = row
        if row["delta_pp"] < 0:
            regressions.append({"category": cat, **row})

    baseline_passed = sum(int(c["passed"]) for c in cases)
    improved_passed = sum(1 for c in cases if improved_by_id[c["id"]]["passed"])
    n = len(cases)
    return {
        "baseline_pass_rate": baseline_passed / n,
        "improved_pass_rate": improved_passed / n,
        "delta_pass_rate_pp": (improved_passed - baseline_passed) / n * 100.0,
        "wins": wins,
        "losses": losses,
        "ties": n - wins - losses,
        "categories": categories,
        "regressions": regressions,
    }


def run_improvement(
    validation: dict[str, Any],
    *,
    budget: int,
    generate: Callable[[dict[str, Any]], list[dict[str, Any]]],
    train: Callable[[str, list[dict[str, Any]]], str],
    evaluate: Callable[[str], list[dict[str, Any]]],
) -> dict[str, Any]:
    """Run one bounded improvement round: generate -> train -> evaluate, each callback once.

    `generate(plan)` returns independent new records (ids must not collide with
    validation ids), `train(parent_model_dir, records)` returns the child model dir
    (must differ from the parent, so the parent is never overwritten), and
    `evaluate(child_model_dir)` scores the exact same validation case IDs so the
    reported delta is paired. A no-op plan (budget 0 or no validation failures)
    returns before any callback runs. Final benchmark/test data is never used.
    """
    _validate_budget(budget)
    cases = _validate_report(validation)
    plan = plan_improvement(validation, budget=budget)
    parent = validation["model_dir"]
    validation_ids = {case["id"] for case in cases}

    result: dict[str, Any] = {
        "plan": plan,
        "generated": 0,
        "parent_model_dir": parent,
        "child_model_dir": None,
        "baseline_pass_rate": sum(int(c["passed"]) for c in cases) / len(cases),
        "improved_pass_rate": None,
        "delta_pass_rate_pp": None,
        "wins": 0,
        "losses": 0,
        "ties": len(cases),
        "categories": {},
        "regressions": [],
    }
    if plan["planned_total"] == 0:
        return result

    records = generate(plan)
    result["generated"] = _validate_generated(records, validation_ids)

    child = train(parent, records)
    if not isinstance(child, str) or not child:
        raise ValueError("train must return a non-empty child model dir")
    if os.path.normpath(child) == os.path.normpath(parent):
        raise ValueError("trained child model dir must not overwrite the parent model dir")
    result["child_model_dir"] = child

    improved_by_id = _validate_evaluation(evaluate(child), validation_ids)
    delta = _paired_delta(cases, improved_by_id)
    result.update(delta)
    return result