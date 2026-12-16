# support-triage

Experimental recipe: a tiny on-device model that routes inbound support
tickets into a strict JSON triage — `queue` (billing / account / technical /
shipping / sales / spam), `priority` (low / normal / high / urgent),
`summary`, and `needs_human`.

## Why this recipe

First-line triage is repetitive and rule-shaped: a small distilled model can
pre-sort the queue before any human or larger model sees it, keeping
urgent incidents (outages, data loss, lockouts) flagged correctly.

## Layout

- `project.yaml` — model presets, teacher endpoint, dataset and eval config.
- `prompts/` — teacher and student system prompts defining the JSON contract.
- `schema/output.schema.json` — strict output schema enforced at train time.
- `invariants.py` — domain rules (spam is low + no human, urgent needs a
  human, outage category is always urgent).
- `generators/scenarios.py` — scenario templates; delegates to
  `core.recipes.sample_recipe_scenarios`.
- `seeds/starter.jsonl` — 13 hand-checked starter examples.
- `evals/cases/heldout.json` — heldout cases `{id, user_text, category,
  expected, family_id}`, disjoint from the seeds.

## Run it

```bash
cutter-lm generate --project support-triage --count 400
cutter-lm filter --project support-triage
cutter-lm train --project support-triage --model qwen3-0.6b --dry-run
```

Generation requires a local teacher server at the URL in `project.yaml`
(LM Studio or any OpenAI-compatible endpoint); no network access is used by
the repo itself. Validate the recipe at any time:

```python
from core.recipes import validate_recipe
print(validate_recipe("support-triage"))
```

## Evaluate

`project.yaml` wires `eval` to the shared scorer at
`../example/evals/score_cases.py`, which sends real requests to a served
model, checks each `evals/cases/heldout.json` case against
`schema/output.schema.json`, and prints parseable metrics:

```bash
cutter-lm eval --project support-triage --run latest
```

## Status

Untrained experimental recipe. No benchmark claims are made; scores only
appear after a real `cutter-lm eval` run is recorded in `registry/`.