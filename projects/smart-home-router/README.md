# smart-home-router

Experimental recipe: a tiny on-device model that routes natural-language home
commands into a strict JSON intent — `set_state`, `query_state`, `scene`, or
`refuse` — with `device` (light / thermostat / lock / speaker / blind),
`room`, `state`, `temperature` (10–32), and `scene` fields.

## Why this recipe

Home voice control is safety-critical and latency-sensitive. Baking the
policy into the fine-tune matters here: locking is allowed, **unlocking is
always refused**, and instruction-override attempts are refused too.

## Layout

- `project.yaml` — model presets, teacher endpoint, dataset and eval config.
- `prompts/` — teacher and student system prompts defining the JSON contract.
- `schema/output.schema.json` — strict output schema enforced at train time.
- `invariants.py` — domain rules (unlock states rejected, safety category
  must refuse, scene needs a name, temperature range 10–32).
- `generators/scenarios.py` — scenario templates; delegates to
  `core.recipes.sample_recipe_scenarios`.
- `seeds/starter.jsonl` — 14 hand-checked starter examples.
- `evals/cases/heldout.json` — heldout cases `{id, user_text, category,
  expected, family_id}`, disjoint from the seeds.

## Run it

```bash
cutter-lm generate --project smart-home-router --count 400
cutter-lm filter --project smart-home-router
cutter-lm train --project smart-home-router --model qwen3-0.6b --dry-run
```

Generation requires a local teacher server at the URL in `project.yaml`
(LM Studio or any OpenAI-compatible endpoint); no network access is used by
the repo itself. Validate the recipe at any time:

```python
from core.recipes import validate_recipe
print(validate_recipe("smart-home-router"))
```

## Evaluate

`project.yaml` wires `eval` to the shared scorer at
`../example/evals/score_cases.py`, which sends real requests to a served
model, checks each `evals/cases/heldout.json` case against
`schema/output.schema.json`, and prints parseable metrics:

```bash
cutter-lm eval --project smart-home-router --run latest
```

## Status

Untrained experimental recipe. No benchmark claims are made; scores only
appear after a real `cutter-lm eval` run is recorded in `registry/`.