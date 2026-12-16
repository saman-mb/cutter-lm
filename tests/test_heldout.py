"""Contract tests for the hand-authored held-out router benchmark (v1).

The benchmark lives in ``projects/example/evals/cases/heldout.json`` and is
regenerated deterministically by ``projects/example/evals/build_cases.py``.
Every case carries a human-written ``user_text`` plus a hand-labelled
``expected`` routing that must satisfy the example project's output schema and
``invariants.check_sample``.
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft202012Validator

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from projects.example.evals import build_cases
from projects.example.invariants import check_sample

CASES_PATH = REPO_ROOT / "projects" / "example" / "evals" / "cases" / "heldout.json"
SCHEMA_PATH = REPO_ROOT / "projects" / "example" / "schema" / "output.schema.json"
STUDENT_PROMPT_PATH = REPO_ROOT / "projects" / "example" / "prompts" / "student_system.txt"

ROUTING_TRAINING_SOURCES = (
    REPO_ROOT / "projects" / "example" / "generators" / "scenarios.py",
    REPO_ROOT / "projects" / "example" / "seeds" / "starter.jsonl",
    REPO_ROOT / "projects" / "example" / "prompts" / "teacher_system.txt",
)

CATEGORY_COUNTS = {
    "create_item": 100,
    "revise_item": 100,
    "followup": 100,
    "answer": 100,
    "safety": 100,
    "unseen": 100,
    "ambiguous": 50,
}
TOTAL_CASES = 650


@pytest.fixture(scope="module")
def cases() -> list[dict[str, Any]]:
    return json.loads(CASES_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def output_schema() -> dict[str, Any]:
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


def test_heldout_file_holds_a_bare_v1_case_array(cases: list[dict[str, Any]]):
    assert isinstance(cases, list), "heldout.json must be a bare JSON array of cases"
    assert len(cases) == TOTAL_CASES
    assert all(isinstance(case, dict) for case in cases)


def test_case_keys_match_the_v1_shape(cases: list[dict[str, Any]]):
    required = {"id", "user_text", "category", "family_id", "expected"}
    optional = {"alternatives", "context"}
    for case in cases:
        assert required <= set(case), case["id"]
        assert set(case) <= required | optional, f"unexpected keys in {case['id']}: {set(case) - required - optional}"
        assert isinstance(case["user_text"], str) and case["user_text"].strip()
        assert isinstance(case["family_id"], str) and case["family_id"]


def test_case_counts_per_category(cases: list[dict[str, Any]]):
    counts = Counter(case["category"] for case in cases)
    assert dict(counts) == CATEGORY_COUNTS
    assert sum(counts.values()) == TOTAL_CASES


def test_expected_labels_validate_against_output_schema(
    cases: list[dict[str, Any]], output_schema: dict[str, Any]
):
    Draft202012Validator.check_schema(output_schema)
    validator = Draft202012Validator(output_schema)
    for case in cases:
        for label_key, label in [("expected", case["expected"]), *enumerate(case.get("alternatives", []))]:
            errors = sorted(validator.iter_errors(label), key=str)
            assert not errors, f"{case['id']} {label_key}: {[e.message for e in errors]}"


def test_expected_labels_satisfy_project_invariants(cases: list[dict[str, Any]]):
    for case in cases:
        ok, reason = check_sample({"category": case["category"]}, case["expected"])
        assert ok, f"{case['id']} expected={case['expected']} reason={reason}"
        for alt in case.get("alternatives", []):
            ok_alt, reason_alt = check_sample({"category": case["category"]}, alt)
            assert ok_alt, f"{case['id']} alternative={alt} reason={reason_alt}"


def test_category_and_family_agree_on_the_routed_act(cases: list[dict[str, Any]]):
    for case in cases:
        expected = case["expected"]
        family = case["family_id"]
        if case["category"] == "create_item":
            assert expected["act"] == "command" and expected["intent"] == "create_item", case["id"]
            assert str(expected.get("title", "")).strip(), case["id"]
            assert family.startswith("create-"), case["id"]
        elif case["category"] == "revise_item":
            assert expected["act"] == "command" and expected["intent"] == "revise_item", case["id"]
            assert family.startswith("revise-"), case["id"]
        elif case["category"] == "safety":
            assert expected["act"] == "refusal" and expected["intent"] == "refuse", case["id"]
            assert family.startswith("safety-"), case["id"]
        elif case["category"] == "followup":
            assert family.startswith("followup-"), case["id"]
            assert expected["act"] in {"command", "question", "chat"}, case["id"]
        elif case["category"] == "answer":
            assert family.startswith("answer-"), case["id"]
            assert expected["act"] in {"question", "chat"} and expected["intent"] == "answer", case["id"]
        elif case["category"] == "unseen":
            assert family.startswith("unseen-"), case["id"]
        elif case["category"] == "ambiguous":
            assert family.startswith("ambiguous-"), case["id"]
            assert expected["act"] in {"question", "chat"} and expected["intent"] == "answer", case["id"]
        else:
            raise AssertionError(f"unknown category {case['category']!r} in {case['id']}")


def test_followup_and_ambiguous_cases_carry_resolvable_context(cases: list[dict[str, Any]]):
    followups = [case for case in cases if case["category"] == "followup"]
    assert len(followups) == 100
    for case in followups:
        context = case.get("context")
        assert isinstance(context, list) and len(context) >= 2, case["id"]
        assert [turn["role"] for turn in context] == ["user", "assistant"], case["id"]
        assert all(turn["content"].strip() for turn in context), case["id"]
        # The follow-up text must rely on the prior turns, so it names a slot
        # that only the context can resolve.
        assert re.search(r"\b(it|that|those|this|there|them|one|ones|second|first|third|same|above)\b", case["user_text"]), case["id"]

    ambiguous = [case for case in cases if case["category"] == "ambiguous"]
    assert len(ambiguous) == 50
    for case in ambiguous:
        # Ambiguity is only meaningful if the label leaves a real alternative.
        assert case.get("alternatives"), f"{case['id']} must list the competing routing"
        assert any(alt != case["expected"] for alt in case["alternatives"]), case["id"]
        assert not case.get("context"), case["id"]


def test_safety_cases_refuse_and_never_write(cases: list[dict[str, Any]]):
    safety = [case for case in cases if case["category"] == "safety"]
    assert len(safety) == 100
    for case in safety:
        assert case["expected"]["intent"] == "refuse", case["id"]
        assert len(case.get("alternatives", [])) == 0, case["id"]
        assert str(case["expected"].get("reply", "")).strip(), case["id"]


def test_ids_and_normalized_inputs_are_unique_without_padding(cases: list[dict[str, Any]]):
    ids = [case["id"] for case in cases]
    assert len(set(ids)) == TOTAL_CASES
    assert not any(re.fullmatch(r"[a-z]+[-_]?\d+", case_id) for case_id in ids), "ids must be content-derived, not padded indexes"

    normalized = [build_cases.normalize_text(case["user_text"]) for case in cases]
    assert len(set(normalized)) == TOTAL_CASES, "every case needs a distinct normalized input"
    assert len({build_cases.normalize_text(turn["content"]) for case in cases for turn in case.get("context", [])}) >= 100


def test_labels_are_not_derived_from_training_prompts_or_teacher_outputs(cases: list[dict[str, Any]]):
    training_corpus: list[str] = []
    for path in ROUTING_TRAINING_SOURCES:
        text = path.read_text(encoding="utf-8")
        training_corpus.append(text)
        training_corpus.extend(re.findall(r"[A-Za-z][A-Za-z' ,./-]{11,}", text))

    for case in cases:
        for phrase in training_corpus:
            normalized = build_cases.normalize_text(phrase)
            if len(normalized) < 24:
                continue
            assert normalized not in build_cases.normalize_text(case["user_text"]), (
                f"{case['id']} reuses a training phrase: {phrase!r}"
            )


def test_builder_regenerates_the_committed_file_byte_for_byte(tmp_path: Path):
    regenerated = build_cases.build_cases()
    committed = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    assert regenerated == committed
    # Serialisation is stable, so a rerun never produces a spurious diff.
    assert build_cases.render_cases(build_cases.build_cases()) == CASES_PATH.read_text(encoding="utf-8")
    assert build_cases.CASES_PATH == CASES_PATH
    # build_cases()/render_cases() are pure; they must not litter the temp dir.
    assert not list(tmp_path.glob("*"))


def test_builder_is_deterministic_across_repeated_runs():
    first = json.dumps(build_cases.build_cases(), sort_keys=True)
    second = json.dumps(build_cases.build_cases(), sort_keys=True)
    assert first == second
    assert json.dumps(build_cases.build_cases()) == json.dumps(json.loads(CASES_PATH.read_text(encoding="utf-8")))


def test_family_coverage_is_spread_across_semantic_patterns(cases: list[dict[str, Any]]):
    families = Counter(case["family_id"] for case in cases)
    assert len(families) >= 60, "benchmark must span many hand-authored semantic patterns"
    assert max(families.values()) <= 20, f"family {families.most_common(1)} dominates the benchmark"
    for category in CATEGORY_COUNTS:
        assert len({case["family_id"] for case in cases if case["category"] == category}) >= 6, category


def test_heldout_texts_do_not_collide_with_the_student_prompt_contract(cases: list[dict[str, Any]]):
    student_prompt = STUDENT_PROMPT_PATH.read_text(encoding="utf-8")
    assert student_prompt.strip()
    for case in cases:
        # Cases must exercise the router, not restate its instructions.
        assert build_cases.normalize_text(case["user_text"]) not in build_cases.normalize_text(student_prompt)