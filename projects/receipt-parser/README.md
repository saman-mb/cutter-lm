# receipt-parser

Experimental recipe: a tiny on-device model that turns photographed or typed
receipt text into a strict JSON extraction — `merchant`, `date`
(YYYY-MM-DD or omitted), `currency` (USD / EUR / GBP / JPY), `total`
(number or null), and `line_items` (array of `{name, price}`).

## Why this recipe

Receipt digitization is a narrow, high-volume extraction task that suits a
small distilled model running fully on device. The contract is deliberately
conservative: values are read exactly as printed, and an illegible or absent
total becomes `null` instead of a guess.

## Layout

- `project.yaml` — model presets, teacher endpoint, dataset and eval config.
- `prompts/` — teacher and student system prompts defining the JSON contract.
- `schema/output.schema.json` — strict output schema enforced at train time.
- `invariants.py` — domain rules (merchant required, currency in the allowed
  set, non-negative numeric totals and prices, `missing_total` category must
  keep total null).
- `generators/scenarios.py` — scenario templates; delegates to
  `core.recipes.sample_recipe_scenarios`.
- `seeds/starter.jsonl` — 12 hand-checked starter examples.
- `evals/cases/heldout.json` — heldout cases `{id, user_text, category,
  expected, family_id}`, disjoint from the seeds.

## Run it

```bash
cutter-lm generate --project receipt-parser --count 400
cutter-lm filter --project receipt-parser
cutter-lm train --project receipt-parser --model qwen3-0.6b --dry-run
```

Generation requires a local teacher server at the URL in `project.yaml`
(LM Studio or any OpenAI-compatible endpoint); no network access is used by
the repo itself. Validate the recipe at any time:

```python
from core.recipes import validate_recipe
print(validate_recipe("receipt-parser"))
```

## Evaluate

`project.yaml` wires `eval` to the shared scorer at
`../example/evals/score_cases.py`, which sends real requests to a served
model, checks each `evals/cases/heldout.json` case against
`schema/output.schema.json`, and prints parseable metrics:

```bash
cutter-lm eval --project receipt-parser --run latest
```

## Status

Untrained experimental recipe. No benchmark claims are made; scores only
appear after a real `cutter-lm eval` run is recorded in `registry/`.