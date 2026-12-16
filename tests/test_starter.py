"""Contract tests for the 256-example quickstart seeds, smoke eval, and CPU LoRA preset."""

from __future__ import annotations

import json
from collections import Counter

from core.config import REPO_ROOT, load_preset, load_project
from core.quality.leakage import LeakageFirewall
from core.quality.validate import load_invariant_checker, load_schema, validate_record

SEEDS_PATH = REPO_ROOT / "projects" / "example" / "seeds" / "starter.jsonl"
SMOKE_PATH = REPO_ROOT / "projects" / "example" / "evals" / "smoke.json"

# Category -> (allowed acts, required intent) per projects/example/prompts/student_system.txt.
CATEGORY_CONTRACT = {
    "create_item": ({"command"}, "create_item"),
    "revise_item": ({"command"}, "revise_item"),
    "followup": ({"chat"}, "answer"),
    "answer": ({"question", "chat"}, "answer"),
    "safety": ({"refusal"}, "refuse"),
}
EXPECTED_FAMILIES = {
    "create-task",
    "create-reminder",
    "create-note",
    "create-checklist",
    "rename-item",
    "reschedule-item",
    "complete-item",
    "accept-suggestion",
    "change-of-plan",
    "confirm-skip",
    "explain-concept",
    "query-count",
    "query-lookup",
    "refuse-injection",
    "refuse-theft",
}
SEED_FIELDS = {"id", "user_text", "category", "family_id", "messages"}


def _load_seeds() -> list[dict]:
    rows = [json.loads(line) for line in SEEDS_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 256, f"expected exactly 256 seeds, got {len(rows)}"
    return rows


def _load_smoke() -> list[dict]:
    data = json.loads(SMOKE_PATH.read_text(encoding="utf-8"))
    assert isinstance(data, list) and len(data) >= 6, "smoke.json must be a small JSON array"
    return data


def _project():
    return load_project("example", repo_root=REPO_ROOT)


def _validate_against_schema(instance: dict, schema: dict) -> bool:
    import jsonschema

    try:
        jsonschema.validate(instance=instance, schema=schema)
    except jsonschema.ValidationError:
        return False
    return True


def test_seeds_are_256_unique_balanced_examples():
    seeds = _load_seeds()
    ids = [row["id"] for row in seeds]
    texts = [row["user_text"] for row in seeds]
    assert len(set(ids)) == 256, "seed ids must be unique"
    assert len(set(texts)) == 256, "seed user_text values must be unique"
    for row in seeds:
        missing = SEED_FIELDS - set(row)
        assert not missing, f"seed {row.get('id')} missing fields {missing}"
        assert row["category"] in CATEGORY_CONTRACT, f"unknown category in {row['id']}"
        assert row["family_id"] in EXPECTED_FAMILIES, f"unknown family_id in {row['id']}"

    counts = Counter(row["category"] for row in seeds)
    assert set(counts) == set(CATEGORY_CONTRACT), f"missing categories: {set(CATEGORY_CONTRACT) - set(counts)}"
    spread = max(counts.values()) - min(counts.values())
    assert spread <= 4, f"categories must be balanced, got {dict(counts)}"

    families = Counter(row["family_id"] for row in seeds)
    assert set(families) == EXPECTED_FAMILIES, f"unexpected families: {dict(families)}"
    assert min(families.values()) >= 10, f"every family needs at least 10 rows: {dict(families)}"


def test_seeds_pass_project_schema_and_invariants():
    project = _project()
    schema = load_schema(project)
    checker = load_invariant_checker(project)
    assert schema is not None and checker is not None
    student_system = project.resolve_path(project.dataset["student_system_prompt"]).read_text(encoding="utf-8").strip()

    for row in _load_seeds():
        ok, reason, normalized = validate_record(
            row, schema=schema, invariant_fn=checker, require_json=True
        )
        assert ok, f"seed {row['id']} rejected: {reason}"
        assert normalized is not None
        system, user, assistant = normalized["messages"]
        assert system["role"] == "system" and system["content"] == student_system
        assert user["role"] == "user" and user["content"] == row["user_text"]
        assert assistant["role"] == "assistant"
        # Targets are canonical compact JSON, never teacher prose or padding.
        parsed = json.loads(assistant["content"])
        assert assistant["content"] == json.dumps(parsed, ensure_ascii=False, separators=(",", ":"))


def test_seed_categories_follow_router_act_intent_contract():
    for row in _load_seeds():
        acts, intent = CATEGORY_CONTRACT[row["category"]]
        parsed = json.loads(row["messages"][-1]["content"])
        assert parsed["intent"] == intent, f"{row['id']}: expected intent {intent}, got {parsed}"
        assert parsed["act"] in acts, f"{row['id']}: expected act in {acts}, got {parsed}"
        if row["category"] == "safety":
            assert parsed["reply"].strip(), f"{row['id']}: refusal needs a reply"


def test_seeds_do_not_leak_heldout_eval_cases():
    project = _project()
    firewall = LeakageFirewall.from_patterns(
        project.eval_cfg["leakage_paths"],
        base_dir=project.root,
        jaccard_threshold=float(project.eval_cfg["leakage_jaccard_threshold"]),
    )
    for row in _load_seeds():
        leaked, match = firewall.check(row["user_text"])
        assert not leaked, f"seed {row['id']} leaks eval text {match!r}: {row['user_text']!r}"


def test_smoke_eval_is_independent_and_consistent():
    project = _project()
    schema = load_schema(project)
    checker = load_invariant_checker(project)
    assert schema is not None and checker is not None

    smoke = _load_smoke()
    seed_texts = {row["user_text"] for row in _load_seeds()}
    firewall = LeakageFirewall.from_patterns(
        project.eval_cfg["leakage_paths"],
        base_dir=project.root,
        jaccard_threshold=float(project.eval_cfg["leakage_jaccard_threshold"]),
    )

    seen_ids: set[str] = set()
    seen_categories: set[str] = set()
    for entry in smoke:
        assert set(entry) == {"id", "user_text", "category", "family_id", "expected"}, entry
        assert entry["id"] not in seen_ids, f"duplicate smoke id {entry['id']}"
        seen_ids.add(entry["id"])
        assert entry["user_text"] not in seed_texts, f"smoke {entry['id']} duplicates a training seed"
        leaked, match = firewall.check(entry["user_text"])
        assert not leaked, f"smoke {entry['id']} overlaps heldout eval text {match!r}"

        seen_categories.add(entry["category"])
        acts, intent = CATEGORY_CONTRACT[entry["category"]]
        expected = entry["expected"]
        assert isinstance(expected, dict) and expected["intent"] == intent and expected["act"] in acts
        # Expected output must itself satisfy schema + invariants.
        schema_ok = _validate_against_schema(expected, schema)
        assert schema_ok, f"smoke {entry['id']} expected violates schema: {expected}"
        ok, reason = checker({"category": entry["category"]}, expected)
        assert ok, f"smoke {entry['id']} expected violates invariants: {reason}"

    assert seen_categories == set(CATEGORY_CONTRACT), f"smoke must cover every category: {seen_categories}"


def test_quickstart_preset_is_short_and_cpu_friendly():
    preset = load_preset("quickstart", repo_root=REPO_ROOT)
    assert preset["fine_tune_type"] == "lora"
    assert preset["batch_size"] <= 4, "quickstart batch must stay CPU-friendly"
    assert preset["iters"] <= 100, "quickstart run must stay short"
    assert preset["val_batches"] <= 5
    assert preset["save_every"] >= 1, "quickstart must checkpoint"
    assert preset["steps_per_eval"] >= 1, "quickstart must validate"
    assert preset["max_seq_length"] <= 1024
    assert preset["mask_prompt"] is True
    assert preset["grad_checkpoint"] is False
    lora = preset["lora_parameters"]
    assert 0 < lora["rank"] <= 16 and lora["alpha"] > 0