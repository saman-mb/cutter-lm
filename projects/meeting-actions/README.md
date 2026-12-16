# meeting-actions

Experimental recipe: a tiny on-device model that turns meeting notes into a
strict JSON extraction — `has_actions` (boolean), `actions` (array of
`{task, owner, due?}`), and `decision` (main decision, or omitted).

## Why this recipe

Action extraction is the most common post-meeting chore and runs fine on a
small model. The contract is deliberately strict: every action needs a
concrete task and a named owner (`unassigned` when none was stated), and
notes without commitments must produce an empty actions array.

## Layout

- `project.yaml` — model presets, teacher endpoint, dataset and eval config.
- `prompts/` — teacher and student system prompts defining the JSON contract.
- `schema/output.schema.json` — strict output schema enforced at train time.
- `invariants.py` — domain rules (has_actions must match the actions array;
  every action needs a task and an owner).
- `generators/scenarios.py` — scenario templates; delegates to
  `core.recipes.sample_recipe_scenarios`.
- `seeds/starter.jsonl` — 10 hand-checked starter examples.
- `evals/cases/heldout.json` — heldout cases `{id, user_text, category,
  expected, family_id}`, disjoint from the seeds.

## Run it

```bash
cutter-lm generate --project meeting-actions --count 400
cutter-lm filter --project meeting-actions
cutter-lm train --project meeting-actions --model qwen3-0.6b --dry-run
```

Generation requires a local teacher server at the URL in `project.yaml`
(LM Studio or any OpenAI-compatible endpoint); no network access is used by
the repo itself. Validate the recipe at any time:

```python
from core.recipes import validate_recipe
print(validate_recipe("meeting-actions"))
```

## Evaluate

`project.yaml` wires `eval` to the shared scorer at
`../example/evals/score_cases.py`, which sends real requests to a served
model, checks each `evals/cases/heldout.json` case against
`schema/output.schema.json`, and prints parseable metrics:

```bash
cutter-lm eval --project meeting-actions --run latest
```

## Status

Untrained experimental recipe. No benchmark claims are made; scores only
appear after a real `cutter-lm eval` run is recorded in `registry/`.