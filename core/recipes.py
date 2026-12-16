"""Catalog helpers for the runnable experimental recipes under projects/.

Recipes are project directories whose project.yaml declares ``kind: recipe``.
This module exposes JSON-friendly discovery helpers (``list_recipes``,
``recipe_info``, ``validate_recipe``) plus the shared scenario builder that
every recipe's generators/scenarios.py delegates to, so recipe generators stay
thin domain-specific template packs.
"""

from __future__ import annotations

import json
import random
from typing import Any

import jsonschema
import yaml

from core.config import REPO_ROOT, ProjectConfig, load_project
from core.quality.validate import load_invariant_checker, validate_record

MIN_SEED_EXAMPLES = 8
MIN_HELDOUT_CASES = 1
HELDOUT_REQUIRED_KEYS = ("id", "user_text", "category", "expected", "family_id")
REQUIRED_PROMPT_KEYS = ("teacher_system_prompt", "student_system_prompt")
REQUIRED_DATASET_KEYS = ("schema_path", *REQUIRED_PROMPT_KEYS)


def _iter_project_configs(repo_root=REPO_ROOT) -> list[ProjectConfig]:
    projects_dir = repo_root / "projects"
    configs: list[ProjectConfig] = []
    for entry in sorted(projects_dir.iterdir()):
        if not entry.is_dir() or not (entry / "project.yaml").is_file():
            continue
        try:
            configs.append(load_project(entry.name, repo_root=repo_root))
        except (OSError, yaml.YAMLError):
            continue
    return configs


def list_recipes(repo_root=REPO_ROOT) -> list[str]:
    """Return sorted recipe names: projects whose project.yaml sets kind: recipe."""
    recipes: list[str] = []
    for proj in _iter_project_configs(repo_root):
        if proj.raw.get("kind") == "recipe":
            recipes.append(proj.name)
    return recipes


def recipe_info(name: str, repo_root=REPO_ROOT) -> dict[str, Any]:
    """Return a JSON-friendly summary for one recipe (counts, paths, categories)."""
    proj = load_project(name, repo_root=repo_root)
    seeds = _load_seed_rows(proj)
    heldout = _load_heldout_rows(proj)
    categories = sorted({str(row.get("category", "")) for row in seeds})
    return {
        "name": proj.name,
        "root": str(proj.root),
        "models": sorted(proj.models.keys()),
        "schema_path": str(proj.resolve_path(proj.dataset.get("schema_path", ""))),
        "seed_count": len(seeds),
        "heldout_count": len(heldout),
        "categories": categories,
    }


def _load_seed_rows(proj: ProjectConfig) -> list[dict[str, Any]]:
    path = proj.root / "seeds" / "starter.jsonl"
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            parsed = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            rows.append(parsed)
    return rows


def _load_heldout_rows(proj: ProjectConfig) -> list[dict[str, Any]]:
    path = proj.root / "evals" / "cases" / "heldout.json"
    if not path.is_file():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []
    return [row for row in data if isinstance(row, dict)] if isinstance(data, list) else []


def validate_recipe(name: str, repo_root=REPO_ROOT) -> dict[str, Any]:
    """Check one recipe end-to-end and return a JSON-friendly report.

    Verifies project.yaml, output schema, prompt files, invariants, seed
    examples (count, uniqueness, schema + invariant validity), and heldout
    cases (shape, uniqueness, schema-valid expectations, no training overlap).
    """
    errors: list[str] = []
    try:
        proj = load_project(name, repo_root=repo_root)
    except FileNotFoundError as exc:
        return {"name": name, "ok": False, "errors": [str(exc)], "seed_count": 0, "heldout_count": 0}

    schema: dict[str, Any] | None = None
    schema_path = proj.dataset.get("schema_path")
    if not schema_path:
        errors.append("missing dataset.schema_path")
    else:
        path = proj.resolve_path(schema_path)
        if not path.is_file():
            errors.append(f"schema not found: {schema_path}")
        else:
            try:
                schema = json.loads(path.read_text(encoding="utf-8"))
                jsonschema.validators.validator_for(schema).check_schema(schema)
            except (json.JSONDecodeError, jsonschema.SchemaError) as exc:
                errors.append(f"invalid output schema: {exc}")

    for key in REQUIRED_DATASET_KEYS:
        rel = proj.dataset.get(key)
        if not rel or not proj.resolve_path(rel).is_file():
            errors.append(f"missing {key}: {rel}")

    invariant_fn = load_invariant_checker(proj)
    if invariant_fn is None:
        errors.append("missing invariants.py check_sample")

    seeds = _load_seed_rows(proj)
    seed_ids: set[str] = set()
    seed_texts: set[str] = set()
    for index, row in enumerate(seeds):
        row_id = str(row.get("id", f"line_{index}"))
        if row_id in seed_ids:
            errors.append(f"duplicate seed id: {row_id}")
        seed_ids.add(row_id)
        text = str(row.get("user_text", "")).strip().lower()
        if text and text in seed_texts:
            errors.append(f"duplicate seed user_text at {row_id}")
        seed_texts.add(text)
        ok, reason, _ = validate_record(
            row,
            schema=schema,
            invariant_fn=invariant_fn,
            require_json=bool(proj.dataset.get("require_json", True)),
        )
        if not ok:
            errors.append(f"invalid seed {row_id}: {reason}")
    if len(seeds) < MIN_SEED_EXAMPLES:
        errors.append(f"too few seeds: {len(seeds)} < {MIN_SEED_EXAMPLES}")

    heldout = _load_heldout_rows(proj)
    heldout_ids: set[str] = set()
    for index, case in enumerate(heldout):
        case_id = str(case.get("id", f"case_{index}"))
        if case_id in heldout_ids:
            errors.append(f"duplicate heldout id: {case_id}")
        heldout_ids.add(case_id)
        missing = [key for key in HELDOUT_REQUIRED_KEYS if key not in case]
        if missing:
            errors.append(f"heldout {case_id} missing keys: {missing}")
            continue
        if str(case["user_text"]).strip().lower() in seed_texts:
            errors.append(f"heldout {case_id} overlaps a training seed")
        if schema is not None:
            try:
                jsonschema.validate(instance=case["expected"], schema=schema)
            except jsonschema.ValidationError as exc:
                errors.append(f"heldout {case_id} expected fails schema: {exc.message}")
    if len(heldout) < MIN_HELDOUT_CASES:
        errors.append(f"too few heldout cases: {len(heldout)} < {MIN_HELDOUT_CASES}")

    return {
        "name": proj.name,
        "ok": not errors,
        "errors": errors,
        "seed_count": len(seeds),
        "heldout_count": len(heldout),
    }


def sample_recipe_scenarios(
    project: ProjectConfig,
    *,
    count: int,
    seed: int,
    templates: dict[str, tuple[str, ...]],
    weights: dict[str, int],
    categories: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Shared scenario builder for recipe generators.

    Picks `count` (user_text, category) pairs from `templates`/`weights`,
    loads the project's teacher and student system prompts, and returns rows
    with the same shape core.teacher.generator expects.
    """
    rng = random.Random(seed)
    dataset = project.dataset
    teacher_rel = dataset.get("teacher_system_prompt")
    student_rel = dataset.get("student_system_prompt")
    if not teacher_rel or not student_rel:
        raise KeyError(
            "dataset.teacher_system_prompt and dataset.student_system_prompt are required"
        )
    teacher_system = project.resolve_path(teacher_rel).read_text(encoding="utf-8").strip()
    student_system = project.resolve_path(student_rel).read_text(encoding="utf-8").strip()

    if categories:
        unknown = [cat for cat in categories if cat not in weights]
        if unknown:
            raise ValueError(
                f"Unknown scenario categories: {unknown}. Valid: {sorted(weights)}"
            )
        allowed = list(categories)
        pick_weights = [weights[cat] for cat in allowed]
    else:
        allowed = list(weights)
        pick_weights = list(weights.values())

    prefix = project.name if seed == 42 and not categories else f"{project.name}_s{seed}"
    rows: list[dict[str, Any]] = []
    for index in range(count):
        category = rng.choices(allowed, weights=pick_weights, k=1)[0]
        user_text = rng.choice(templates[category])
        student_user = f"User: {user_text}\nONLY JSON above."
        rows.append(
            {
                "id": f"{prefix}_{index:05d}",
                "category": category,
                "user_text": user_text,
                "student_system": student_system,
                "student_user": student_user,
                "teacher_messages": [
                    {"role": "system", "content": teacher_system},
                    {"role": "user", "content": student_user},
                ],
                "meta": {"category": category},
            }
        )
    return rows