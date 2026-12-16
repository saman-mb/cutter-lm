# Flagship Example: Frozen Reproducibility Protocol

This document freezes the reproducibility protocol for the flagship example run
of the `example` project. The machine-readable contract lives in
`configs/flagship.yaml` and is guarded by `tests/test_flagship.py`: any drift
in a frozen value fails the test suite. This protocol pins inputs and
procedure — it deliberately contains **no training or evaluation results**.

## Pinned model identities

All models are pinned to exact upstream revisions so a rerun loads byte-identical
weights.

| Role | Model | Revision | Precision | Training |
| --- | --- | --- | --- | --- |
| Teacher | Qwen/Qwen3-8B | `b968826d9c46dd6066d109eabc6255188de91218` | BF16 | none (gateway only) |
| Student | Qwen3-0.6B | `c1899de289a04d12100db370d81485cdf75e47ca` | BF16 | LoRA |
| Student | Qwen3-1.7B | `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` | BF16 | LoRA |

The teacher is consumed **via the gateway** only (see
`projects/example/project.yaml` `teacher.base_url`); no local teacher inference
is part of this protocol.

## Determinism

- Global seed: **42** for generation, filtering/splitting, and training.
- Student fine-tuning uses BF16 LoRA via the repo's standard training path
  (`core/train/runner.py` with the `lora_0.6b_bf16` / `lora_1.7b_bf16`
  presets).

## Dataset freeze

- **Accepted examples: 4000.** Only teacher-generated records that pass the
  project schema and invariant validation count toward the frozen set.
- **Validation: 15% by group.** The train/validation split is stratified by
  group (`core/quality/split.py`), holding out 15% of accepted examples.
- **Heldout: 650 examples, isolated.** A separate 650-example heldout set is
  kept isolated from generation, filtering, training, and tuning decisions; it
  is touched only for the final evaluation.
- **0.6B validation-only improvement budget.** The Qwen3-0.6B student may run
  exactly **one** improvement run drawing at most **1000 additional training
  examples**, judged on validation only. No further tuning loops are permitted.
  The Qwen3-1.7B student gets no improvement runs.

## Export freeze

Each accepted student run exports exactly two delivery formats:

- **MLX4** (4-bit MLX artifacts)
- **GGUF** with **Q4_K_M** quantization

## Procedure

1. Verify every pinned revision above before generating data.
2. Generate teacher data through the gateway with seed 42; validate against
   `projects/example/schema/output.schema.json` and project invariants; the
   frozen accepted set is 4000 examples.
3. Run the group-based split (15% validation) and carve out the isolated
   650-example heldout set.
4. Train both BF16 LoRA students with seed 42. If used, apply the single
   validation-only improvement to the 0.6B student, drawing at most 1000
   additional training examples.
5. Export MLX4 and GGUF Q4_K_M artifacts; record checksums via
   `core/manifests.py` manifests.
6. Evaluate on the isolated heldout set exactly once per student.

Any change to a pinned value (revision, seed, counts, ratios, budgets, export
formats) is a protocol change: update `configs/flagship.yaml` and
`tests/test_flagship.py` together in a reviewed commit.