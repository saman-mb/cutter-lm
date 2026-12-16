"""Source-named tests for the frozen flagship reproducibility protocol.

configs/flagship.yaml is the machine-readable contract referenced by
docs/flagship.md. These tests freeze the agreed protocol values: they fail if
any value drifts, and they must never be used to record training results —
no results belong in this config or these tests.
"""

from __future__ import annotations

import re

from core.config import REPO_ROOT, load_preset

TEACHER_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
STUDENT_06B_REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
STUDENT_17B_REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
_SHA = re.compile(r"^[0-9a-f]{40}$")


def _students(cfg: dict) -> dict[str, dict]:
    return {s["alias"]: s for s in cfg["students"]}


def test_flagship_preset_loads_via_shared_loader():
    cfg = load_preset("flagship")
    assert isinstance(cfg, dict)
    assert cfg["schema_version"] == 1


def test_seed_is_frozen():
    assert load_preset("flagship")["seed"] == 42


def test_teacher_is_qwen3_8b_bf16_pinned_revision_via_gateway():
    teacher = load_preset("flagship")["teacher"]
    assert teacher["model"] == "Qwen/Qwen3-8B"
    assert teacher["dtype"] == "bf16"
    assert teacher["revision"] == TEACHER_REVISION
    assert _SHA.match(teacher["revision"])
    assert teacher["access"] == "gateway"


def test_students_are_pinned_bf16_lora_qwen3_variants():
    students = _students(load_preset("flagship"))
    assert set(students) == {"qwen3-0.6b", "qwen3-1.7b"}
    assert students["qwen3-0.6b"]["base_model"] == "Qwen/Qwen3-0.6B"
    assert students["qwen3-1.7b"]["base_model"] == "Qwen/Qwen3-1.7B"
    for spec in students.values():
        assert spec["dtype"] == "bf16"
        assert spec["fine_tune"] == "lora"
        assert _SHA.match(spec["revision"])
    assert students["qwen3-0.6b"]["revision"] == STUDENT_06B_REVISION
    assert students["qwen3-1.7b"]["revision"] == STUDENT_17B_REVISION


def test_only_06b_gets_one_validation_only_improvement_run_bounded_by_1000_additional_examples():
    students = _students(load_preset("flagship"))
    improvement = students["qwen3-0.6b"]["validation_only_improvement"]
    assert improvement["allowed"] is True
    assert improvement["max_runs"] == 1
    assert improvement["max_additional_examples"] == 1000
    assert "max_iters" not in improvement
    assert students["qwen3-1.7b"]["validation_only_improvement"]["allowed"] is False


def test_dataset_freeze_acceptance_group_validation_and_heldout():
    dataset = load_preset("flagship")["dataset"]
    assert dataset["accepted_examples"] == 4000
    assert dataset["validation"]["type"] == "group"
    assert dataset["validation"]["ratio"] == 0.15
    assert dataset["heldout"]["examples"] == 650
    assert dataset["heldout"]["isolated"] is True


def test_export_formats_are_mlx4_and_gguf_q4_k_m():
    export = load_preset("flagship")["export"]
    assert list(export["formats"]) == ["mlx4", "gguf"]
    assert export["gguf_quantization"] == "q4_k_m"


def test_config_records_no_results():
    """The frozen config describes the protocol only; results must not leak in."""
    text = (REPO_ROOT / "configs" / "flagship.yaml").read_text(encoding="utf-8")
    for banned in ("accuracy", "pass_rate", "score", "result"):
        assert banned not in text.lower()


def test_flagship_doc_exists_and_pins_every_frozen_identity():
    doc = (REPO_ROOT / "docs" / "flagship.md").read_text(encoding="utf-8")
    for required in (
        "Qwen3-8B",
        TEACHER_REVISION,
        "Qwen3-0.6B",
        STUDENT_06B_REVISION,
        "Qwen3-1.7B",
        STUDENT_17B_REVISION,
        "bf16",
        "LoRA",
        "gateway",
        "42",
        "4000",
        "15%",
        "1000",
        "additional training examples",
        "650",
        "MLX4",
        "Q4_K_M",
        "configs/flagship.yaml",
    ):
        assert required in doc, f"docs/flagship.md is missing frozen value: {required}"