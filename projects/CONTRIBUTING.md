# Contributing experimental recipes

Recipes live under `projects/<name>/` and are discovered by
`core.recipes.list_recipes` when `project.yaml` sets `kind: recipe`.
Every recipe must pass `core.recipes.validate_recipe("<name>")` and
`tests/test_recipes.py` before it is committed.

## Required layout

```
projects/<name>/
  project.yaml            # kind: recipe, models, teacher, dataset, eval, publish
  README.md               # purpose, layout, run commands, no performance claims
  prompts/
    teacher_system.txt    # defines the strict JSON output contract
    student_system.txt
  schema/output.schema.json   # strict JSON Schema (additionalProperties: false)
  invariants.py           # check_sample(record, parsed) -> (ok, reason)
  generators/scenarios.py # TEMPLATES + BUCKET_WEIGHTS, delegates to
                           # core.recipes.sample_recipe_scenarios (do not
                           # reimplement sampling logic)
  seeds/starter.jsonl     # >= 8 hand-checked training seeds
  evals/cases/heldout.json# labelled heldout fixtures, one per family
```

## Seeds and heldout rules

- Each seed row: `{"id", "category", "user_text", "messages"}` where the last
  message is the assistant's strict-JSON answer, schema- and invariant-valid.
- Seed `id`s and `user_text`s must be unique; at least 8 seeds per recipe.
- Each heldout case: `{id, user_text, category, expected, family_id}` with
  `expected` conforming to `schema/output.schema.json`.
- Heldout `user_text` must never overlap a training seed; keep heldout files
  out of any training data path (`eval.leakage_paths` in `project.yaml`).

## Checks

```bash
python -m pytest -q tests/test_recipes.py
ruff check tests/test_recipes.py
python -c "from core.recipes import validate_recipe; print(validate_recipe('<name>'))"
```

Do not record benchmark numbers in READMEs or `registry/` until a real eval
run has been executed and its output captured; recipes ship untrained.