# calendar-assistant

Experimental recipe: a tiny on-device model that turns natural-language
scheduling requests into a strict JSON intent — `create_event`,
`reschedule_event`, `cancel_event`, `query_schedule`, or `refuse` — with
optional `title`, `date` (YYYY-MM-DD), `time` (HH:MM), and `attendees`.

## Why this recipe

Voice and chat calendar control is a natural fit for a small model: the
vocabulary is narrow, the output contract is strict, and privacy-sensitive
refusal behavior (never touch someone else's calendar) belongs in the fine
tune, not just a prompt.

## Layout

- `project.yaml` — model presets, teacher endpoint, dataset and eval config.
- `prompts/` — teacher and student system prompts defining the JSON contract.
- `schema/output.schema.json` — strict output schema enforced at train time.
- `invariants.py` — domain rules (create needs title + date, safety category
  must refuse, refuse needs a reply).
- `generators/scenarios.py` — scenario templates; delegates to
  `core.recipes.sample_recipe_scenarios`.
- `seeds/starter.jsonl` — 12 hand-checked starter examples.
- `evals/cases/heldout.json` — heldout cases `{id, user_text, category,
  expected, family_id}`, disjoint from the seeds.

## Run it

```bash
cutter-lm generate --project calendar-assistant --count 400
cutter-lm filter --project calendar-assistant
cutter-lm train --project calendar-assistant --model qwen3-0.6b --dry-run
```

Generation requires a local teacher server at the URL in `project.yaml`
(LM Studio or any OpenAI-compatible endpoint); no network access is used by
the repo itself. Validate the recipe at any time:

```python
from core.recipes import validate_recipe
print(validate_recipe("calendar-assistant"))
```

## Evaluate

`project.yaml` wires `eval` to the shared scorer at
`../example/evals/score_cases.py`, which sends real requests to a served
model, checks each `evals/cases/heldout.json` case against
`schema/output.schema.json`, and prints parseable metrics:

```bash
cutter-lm eval --project calendar-assistant --run latest
```

## Status

Untrained experimental recipe. No benchmark claims are made; scores only
appear after a real `cutter-lm eval` run is recorded in `registry/`.