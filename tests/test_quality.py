"""Group-aware splitting, eval-leakage prevention, and dataset quality reports."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from core.config import ProjectConfig
from core.quality.leakage import LeakageFirewall
from core.quality.split import build_groups, filter_and_split, stratified_split


def test_firewall_blocks_heldout_family_ids_and_user_text(tmp_path: Path):
    evals = tmp_path / "evals"
    evals.mkdir()
    (evals / "cases.json").write_text(
        json.dumps(
            {
                "cases": [
                    {
                        "id": "heldout-1",
                        "family_id": "fam-secret",
                        "user_text": "do the secret thing",
                        "turns": [{"text": "do the secret thing"}],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    fw = LeakageFirewall.from_patterns(["evals/*.json"], base_dir=tmp_path, jaccard_threshold=0.8)
    assert fw.check_family("fam-secret") is True
    assert fw.check_family("fam-other") is False
    assert fw.check_family(None) is False
    assert fw.check("do the secret thing?")[0] is True
    assert fw.check("tell me about the weather today")[0] is False


def test_build_groups_links_transitive_identifiers_and_requests():
    records = [
        {"id": "1", "scenario_id": "s1"},
        {"id": "2", "source_id": "s1", "conversation_id": "c7"},
        {"id": "3", "conversation_id": "c7"},
        {"id": "4", "user_text": "What is the archive label?"},
        {"id": "5", "user_text": "what is the archive label?!"},
        {"id": "6", "family_id": "f9"},
    ]
    groups = build_groups(records)
    assert sorted(groups) == [sorted([0, 1, 2]), sorted([3, 4]), sorted([5])]


def test_stratified_split_keeps_groups_together_and_is_deterministic():
    rows = [{"id": f"a{i}", "category": "a"} for i in range(20)]
    rows += [{"id": f"b{i}", "category": "b"} for i in range(10)]
    rows += [
        {"id": "x1", "category": "b", "scenario_id": "sb", "user_text": "hello there friend"},
        {"id": "x2", "category": "b", "scenario_id": "sb"},
        {"id": "x3", "category": "b", "source_id": "sb"},
    ]
    train, valid = stratified_split(rows, valid_ratio=0.3, seed=5)
    train2, valid2 = stratified_split(rows, valid_ratio=0.3, seed=5)
    assert [r["id"] for r in train] == [r["id"] for r in train2]
    assert [r["id"] for r in valid] == [r["id"] for r in valid2]
    assert len(train) + len(valid) == 33

    grouped = {"x1", "x2", "x3"}
    in_valid = grouped & {r["id"] for r in valid}
    assert in_valid in (set(), grouped)  # a linked group never straddles the split
    assert {r["category"] for r in valid} == {"a", "b"}  # stratification retained


def test_split_errors_are_actionable():
    singles = [{"id": f"m{i}", "category": "c"} for i in range(6)]
    with pytest.raises(ValueError, match="valid_ratio"):
        stratified_split(singles, valid_ratio=1.5, seed=1)

    one_group = [{"id": f"g{i}", "category": "c", "family_id": "fam"} for i in range(10)]
    with pytest.raises(ValueError, match="unusable"):
        stratified_split(one_group, valid_ratio=0.5, seed=1)


def _assistant(content: str) -> dict:
    return {"role": "assistant", "content": content}


def _json_assistant(payload: dict) -> dict:
    return _assistant(json.dumps(payload, separators=(",", ":")))


def _record(rid: str, cat: str, text: str, **extra) -> dict:
    rec: dict = {"id": rid, "category": cat, "user_text": text}
    rec.update(extra)
    if "messages" not in extra:
        rec["messages"] = [
            {"role": "user", "content": text},
            _json_assistant({"act": "chat", "intent": "answer", "reply": text}),
        ]
    return rec


def test_filter_and_split_blocks_conflicts_and_writes_reports(tmp_path: Path, monkeypatch):
    import core.config as config_mod

    monkeypatch.setattr(config_mod, "REPO_ROOT", tmp_path)
    proj_root = tmp_path / "projects" / "mini"
    (proj_root / "evals").mkdir(parents=True)
    (proj_root / "evals" / "cases.json").write_text(
        json.dumps({"cases": [{"id": "heldout-1", "family_id": "fam-secret", "turns": [{"text": "do the secret thing"}]}]}),
        encoding="utf-8",
    )
    data_dir = tmp_path / "artifacts" / "mini" / "data"
    data_dir.mkdir(parents=True)

    raw = []
    raw += [_record(f"g{i}", "a", f"group member {i}", family_id="famA") for i in range(4)]
    raw += [_record(f"b{i}", "b", f"b distinct text {i}") for i in range(6)]
    raw.append(_record("dup", "b", "b distinct text 0"))  # duplicate of b0
    raw.append(_record("badjson", "b", "injected <script>alert(1)</script>", messages=[
        {"role": "user", "content": "injected <script>alert(1)</script>"},
        _assistant("not json"),
    ]))
    raw.append({"id": "badmessages", "category": "b", "messages": "not-a-list"})
    raw.append({"id": "badlast", "category": "b", "messages": [
        {"role": "user", "content": "hello there friend"},
        {"role": "user", "content": "still no assistant"},
    ]})
    raw.append(_record("famconflict", "b", "a harmless sounding question", family_id="fam-secret"))
    raw.append(_record("leak", "b", "do the secret thing"))

    with (data_dir / "raw.jsonl").open("w", encoding="utf-8") as fh:
        for rec in raw:
            fh.write(json.dumps(rec) + "\n")

    proj = ProjectConfig(
        name="mini",
        root=proj_root,
        raw={},
        dataset={"require_json": True, "valid_ratio": 0.25},
        eval_cfg={"leakage_paths": ["evals/*.json"], "leakage_jaccard_threshold": 0.8},
    )
    summary = filter_and_split(proj, seed=3, tokenizer=lambda text: text.split())

    assert summary["total_in"] == 16
    assert summary["kept"] == 10
    assert summary["train"] == 4
    assert summary["valid"] == 6
    assert summary["rejects"] == {
        "heldout_family": 1,
        "eval_leakage": 1,
        "duplicate": 1,
        "invalid_json": 1,
        "missing_messages": 1,
        "last_message_not_assistant": 1,
    }
    assert summary["categories"] == {"a": 4, "b": 6}
    assert summary["groups"]["total"] == 7  # famA group + 6 singleton groups
    assert summary["groups"]["train"] == 4
    assert summary["groups"]["valid"] == 3  # famA group (4 records) + 2 singletons
    assert summary["split_integrity"]["groups_disjoint"] is True
    assert summary["split_integrity"]["records_partitioned"] is True
    assert summary["diversity"]["unique_user_texts"] == 10
    assert summary["heldout_family_ids"] == 1
    assert summary["tokenizer"] == "supplied"
    assert summary["token_lengths"]["train"]["count"] == 4
    assert summary["token_lengths"]["valid"]["count"] == 6
    assert summary["reject_examples"]["duplicate"][0]["id"] == "dup"

    quality = json.loads((data_dir / "quality.json").read_text(encoding="utf-8"))
    assert quality["categories"] == {"a": 4, "b": 6}
    assert quality["rejects"] == summary["rejects"]
    assert quality["split_integrity"]["groups_disjoint"] is True
    assert quality["token_lengths"]["train"]["p95"] >= quality["token_lengths"]["train"]["min"]

    html = (data_dir / "dataset.html").read_text(encoding="utf-8")
    assert "&lt;script&gt;alert" in html  # untrusted content is escaped
    assert "<script>alert" not in html
    assert (data_dir / "processed" / "filter_report.json").is_file()

    # Without a tokenizer, token lengths are reported as unavailable.
    summary2 = filter_and_split(proj, seed=3)
    assert summary2["token_lengths"] is None
    assert summary2["tokenizer"] is None
    quality2 = json.loads((data_dir / "quality.json").read_text(encoding="utf-8"))
    assert quality2["token_lengths"] is None