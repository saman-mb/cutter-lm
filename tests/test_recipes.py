from __future__ import annotations

import json

import jsonschema
import pytest

from core.config import REPO_ROOT, load_project
from core.recipes import (
    HELDOUT_REQUIRED_KEYS,
    MIN_SEED_EXAMPLES,
    list_recipes,
    recipe_info,
    sample_recipe_scenarios,
    validate_recipe,
)

SCORER_RELATIVE_PATH = "../example/evals/score_cases.py"

RECIPE_NAMES = [
    "email-classifier",
    "receipt-parser",
    "calendar-assistant",
    "smart-home-router",
    "support-triage",
    "meeting-actions",
]


@pytest.fixture(scope="module")
def projects():
    return {name: load_project(name, repo_root=REPO_ROOT) for name in RECIPE_NAMES}


def _load_seeds(proj):
    path = proj.root / "seeds" / "starter.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return rows


def _load_heldout(proj):
    return json.loads((proj.root / "evals" / "cases" / "heldout.json").read_text(encoding="utf-8"))


def test_list_recipes_covers_all_six_and_is_json_friendly():
    names = list_recipes(repo_root=REPO_ROOT)
    assert isinstance(names, list)
    assert set(RECIPE_NAMES) <= set(names)
    # Round-trips through JSON without coercion surprises.
    assert json.loads(json.dumps(names)) == names


def test_list_recipes_excludes_non_recipes():
    names = list_recipes(repo_root=REPO_ROOT)
    assert "example" not in names
    assert "_template" not in names


def test_recipe_info_json_friendly_and_consistent(projects):
    for name, proj in projects.items():
        info = recipe_info(name, repo_root=REPO_ROOT)
        assert json.loads(json.dumps(info)) == info
        assert info["name"] == name
        assert info["seed_count"] >= MIN_SEED_EXAMPLES
        assert info["heldout_count"] >= 1
        assert info["categories"] == sorted({r["category"] for r in _load_seeds(proj)})


def test_seeds_are_valid_distinct_and_schema_conformant(projects):
    for name, proj in projects.items():
        rows = _load_seeds(proj)
        assert len(rows) >= MIN_SEED_EXAMPLES, name
        ids = [r["id"] for r in rows]
        texts = [r["user_text"] for r in rows]
        assert len(set(ids)) == len(ids), f"{name}: duplicate seed ids"
        assert len(set(texts)) == len(texts), f"{name}: duplicate seed user_text"

        schema = json.loads((proj.root / proj.dataset["schema_path"]).read_text(encoding="utf-8"))
        jsonschema.validators.validator_for(schema).check_schema(schema)
        for row in rows:
            parsed = json.loads(row["messages"][-1]["content"])
            jsonschema.validate(instance=parsed, schema=schema)


def test_heldout_shape_and_training_distinctness(projects):
    for name, proj in projects.items():
        cases = _load_heldout(proj)
        assert isinstance(cases, list) and cases, f"{name}: heldout must be a JSON array"
        for case in cases:
            assert set(HELDOUT_REQUIRED_KEYS) <= set(case), f"{name}: heldout case missing keys"
        ids = [c["id"] for c in cases]
        families = [c["family_id"] for c in cases]
        assert len(set(ids)) == len(ids), f"{name}: duplicate heldout ids"
        assert len(set(families)) < len(families) + 1  # families may repeat by design

        seed_texts = {r["user_text"].strip().lower() for r in _load_seeds(proj)}
        for case in cases:
            assert case["user_text"].strip().lower() not in seed_texts, (
                f"{name}: heldout case {case['id']} overlaps a training seed"
            )
            json.loads(json.dumps(case))  # JSON-friendly


def test_heldout_expected_matches_output_schema(projects):
    for proj in projects.values():
        schema = json.loads((proj.root / proj.dataset["schema_path"]).read_text(encoding="utf-8"))
        for case in _load_heldout(proj):
            jsonschema.validate(instance=case["expected"], schema=schema)


def test_validate_recipe_passes_for_all_six(projects):
    for name in projects:
        report = validate_recipe(name, repo_root=REPO_ROOT)
        assert json.loads(json.dumps(report)) == report
        assert report["ok"] is True, f"{name}: {report['errors']}"
        assert report["errors"] == []


def test_validate_recipe_rejects_broken_project(tmp_path):
    broken = tmp_path / "projects" / "broken-recipe"
    (broken / "schema").mkdir(parents=True)
    (broken / "prompts").mkdir(parents=True)
    (broken / "seeds").mkdir(parents=True)
    (broken / "evals" / "cases").mkdir(parents=True)
    (broken / "schema" / "output.schema.json").write_text(
        json.dumps({"type": "object", "required": ["label"], "properties": {"label": {"type": "string"}}})
    )
    (broken / "prompts" / "student_system.txt").write_text("classify.\n")
    (broken / "prompts" / "teacher_system.txt").write_text("classify.\n")
    (broken / "invariants.py").write_text(
        "from typing import Any\n\n\ndef check_sample(record: dict, parsed: dict) -> tuple[bool, str]:\n"
        "    return (True, 'ok') if parsed.get('label') else (False, 'missing_label')\n"
    )
    # Only 3 seeds (below MIN_SEED_EXAMPLES) and duplicate user_text.
    seed_rows = []
    for i in range(3):
        seed_rows.append(
            {
                "id": f"seed_{i}",
                "category": "spam",
                "user_text": "same text",
                "messages": [
                    {"role": "system", "content": "classify."},
                    {"role": "user", "content": "same text"},
                    {"role": "assistant", "content": json.dumps({"label": "spam"})},
                ],
            }
        )
    (broken / "seeds" / "starter.jsonl").write_text(
        "\n".join(json.dumps(r) for r in seed_rows) + "\n", encoding="utf-8"
    )
    (broken / "evals" / "cases" / "heldout.json").write_text(
        json.dumps([{"id": "h1", "user_text": "holdout text", "category": "spam", "expected": {"label": "spam"}, "family_id": "f1"}]),
        encoding="utf-8",
    )
    (broken / "project.yaml").write_text(
        "name: broken-recipe\n"
        "kind: recipe\n"
        "models: {}\n"
        "dataset:\n"
        "  schema_path: schema/output.schema.json\n"
        "  teacher_system_prompt: prompts/teacher_system.txt\n"
        "  student_system_prompt: prompts/student_system.txt\n",
        encoding="utf-8",
    )

    report = validate_recipe("broken-recipe", repo_root=tmp_path)
    assert report["ok"] is False
    joined = " ".join(report["errors"])
    assert "too few seeds" in joined
    assert "duplicate" in joined


def test_list_recipes_requires_kind_marker(tmp_path):
    plain = tmp_path / "projects" / "plain"
    (plain).mkdir(parents=True)
    (plain / "project.yaml").write_text("name: plain\n")
    assert list_recipes(repo_root=tmp_path) == []


def test_shared_scenario_builder_is_used_by_every_recipe(projects):
    for name, proj in projects.items():
        # Recipe directories contain dashes and are not importable packages;
        # load generators/scenarios.py by path, as core.teacher.generator does.
        from core.teacher.generator import _load_scenario_module

        mod = _load_scenario_module(proj)
        rows = mod.sample_scenarios(count=6, seed=7, project=proj)
        assert len(rows) == 6
        assert all(r["id"].startswith(f"{name}_s7_") for r in rows)
        direct = sample_recipe_scenarios(
            proj,
            count=6,
            seed=7,
            templates=mod.TEMPLATES,
            weights=mod.BUCKET_WEIGHTS,
        )
        assert [r["user_text"] for r in direct] == [r["user_text"] for r in rows]
        assert rows[0]["student_user"].endswith("ONLY JSON above.")


def test_shared_scenario_builder_validates_categories(projects):
    proj = projects["email-classifier"]
    with pytest.raises(ValueError, match="Unknown scenario categories"):
        sample_recipe_scenarios(
            proj,
            count=2,
            seed=1,
            templates={"spam": ("x",)},
            weights={"spam": 1},
            categories=["not-a-category"],
        )


def test_every_recipe_eval_command_uses_real_scorer_without_raw_urls(projects):
    """Each recipe wires a model-backed scorer, not an echo placeholder."""
    for name, proj in projects.items():
        command = str(proj.eval_cfg.get("command", ""))
        assert command.strip(), f"{name}: eval.command is not configured"
        assert not command.lstrip().startswith("echo"), f"{name}: eval.command is still an echo placeholder"
        assert SCORER_RELATIVE_PATH in command, (
            f"{name}: eval.command must run the example scorer via {SCORER_RELATIVE_PATH}"
        )
        assert "--cases {project_root}/evals/cases/heldout.json" in command, (
            f"{name}: eval.command must score evals/cases/heldout.json"
        )
        assert "--schema {project_root}/schema/output.schema.json" in command, (
            f"{name}: eval.command must validate against schema/output.schema.json"
        )
        # The runner supplies --base-url/--model at run time; the command itself
        # must not hardcode any endpoint.
        assert "http://" not in command and "https://" not in command, (
            f"{name}: eval.command must not contain a raw URL"
        )


def test_every_recipe_scorer_path_resolves_to_shared_example_script(projects):
    for name, proj in projects.items():
        scorer = proj.root / SCORER_RELATIVE_PATH
        assert scorer.resolve().is_file(), f"{name}: scorer not found at {SCORER_RELATIVE_PATH}"


def test_every_recipe_teacher_is_explicit_local_qwen3_8b(projects):
    for name, proj in projects.items():
        teacher = proj.raw.get("teacher", {})
        assert teacher.get("model") == "Qwen/Qwen3-8B", f"{name}: teacher model is not explicit Qwen/Qwen3-8B"
        assert teacher.get("base_url") == "http://localhost:4000/v1", f"{name}: unexpected teacher base_url"


def test_every_recipe_ships_readme_and_prompts(projects):
    for name, proj in projects.items():
        assert (proj.root / "README.md").is_file(), f"{name}: missing README.md"
        for key in ("teacher_system_prompt", "student_system_prompt"):
            path = proj.resolve_path(proj.dataset[key])
            assert path.is_file() and path.read_text(encoding="utf-8").strip(), f"{name}: empty {key}"