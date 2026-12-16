# email-classifier

Experimental recipe: a tiny on-device model that triages incoming email into
`label` (spam / newsletter / invoice / urgent / personal / other), `priority`
(low / normal / high), and `reply_needed` (boolean), as one strict JSON object.

## Why this recipe

Inbox triage is a high-frequency, low-latency task that suits a small distilled
model running fully on device. The output contract is deliberately narrow so
the host app can route mail without parsing free text.

## Layout

- `project.yaml` — model presets, teacher endpoint, dataset and eval config.
- `prompts/` — teacher and student system prompts defining the JSON contract.
- `schema/output.schema.json` — strict output schema enforced at train time.
- `invariants.py` — domain rules (e.g. spam never requests a reply, urgent
  always means high priority and a reply).
- `generators/scenarios.py` — scenario templates; delegates to
  `core.recipes.sample_recipe_scenarios`.
- `seeds/starter.jsonl` — 12 hand-checked starter examples.
- `evals/cases/heldout.json` — heldout cases `{id, user_text, category,
  expected, family_id}`, disjoint from the seeds.

## Run it

```bash
cutter-lm generate --project email-classifier --count 400
cutter-lm filter --project email-classifier
cutter-lm train --project email-classifier --model qwen3-0.6b --dry-run
```

Generation requires a local teacher server at the URL in `project.yaml`
(LM Studio or any OpenAI-compatible endpoint); no network access is used by
the repo itself. Validate the recipe at any time:

```python
from core.recipes import validate_recipe
print(validate_recipe("email-classifier"))
```

## Evaluate

`project.yaml` wires `eval` to the shared scorer at
`../example/evals/score_cases.py`, which sends real requests to a served
model, checks each `evals/cases/heldout.json` case against
`schema/output.schema.json`, and prints parseable metrics:

```bash
cutter-lm eval --project email-classifier --run latest
```

## Status

Untrained experimental recipe. No benchmark claims are made; scores only
appear after a real `cutter-lm eval` run is recorded in `registry/`.