from __future__ import annotations

import html
import json
import random
from collections import Counter, defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

from core.config import ProjectConfig
from core.quality.leakage import LeakageFirewall, normalize_text
from core.quality.validate import load_invariant_checker, load_schema, validate_record

# Identifier fields that link records into one indivisible generation group.
GROUP_LINK_FIELDS: tuple[str, ...] = ("scenario_id", "family_id", "source_id", "conversation_id")

MAX_REJECT_EXAMPLES = 5


def _request_text(record: dict[str, Any]) -> str:
    """Best-effort student/user request text; tolerates malformed message shapes."""
    user_text = record.get("user_text")
    if isinstance(user_text, str) and user_text.strip():
        return user_text
    texts = _user_message_texts(record)
    return texts[-1] if texts else ""


def _user_message_texts(record: dict[str, Any]) -> list[str]:
    """All user-role message contents in order; tolerates malformed message shapes."""
    texts: list[str] = []
    messages = record.get("messages")
    if isinstance(messages, list):
        for msg in messages:
            if isinstance(msg, dict) and msg.get("role") == "user" and isinstance(msg.get("content"), str):
                texts.append(msg["content"])
    return texts


def _canonical_text(text: str) -> str:
    """Normalize JSON key order so semantically identical JSON collides across records."""
    stripped = text.strip()
    if stripped[:1] in ("{", "["):
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            return stripped
        return json.dumps(parsed, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return stripped


def conversation_dedup_keys(record: dict[str, Any]) -> tuple[str, str] | None:
    """(normalized conversation input, normalized assistant label) for duplicate vs
    label-conflict detection. The input covers every message except the final assistant
    reply, with JSON content canonicalized by key order. Returns None when the record
    carries no usable conversation."""
    messages = record.get("messages")
    if not isinstance(messages, list) or not messages:
        return None
    input_parts = [
        f"{msg.get('role', '')}:{_canonical_text(str(msg.get('content', '')))}"
        for msg in messages[:-1]
        if isinstance(msg, dict)
    ]
    input_key = "\n".join(part for part in input_parts if part.strip(":"))
    last = messages[-1]
    label_key = _canonical_text(str(last.get("content", ""))) if isinstance(last, dict) else ""
    if not input_key and not label_key:
        return None
    return input_key, label_key


def record_group_keys(record: dict[str, Any]) -> list[tuple[str, str]]:
    """Link keys for one record. Identifier values link across the four id fields (a scenario
    carried as source_id in one record equals scenario_id in another), plus normalized request text."""
    keys: list[tuple[str, str]] = []
    for field in GROUP_LINK_FIELDS:
        value = record.get(field)
        if isinstance(value, (str, int)) and str(value).strip():
            keys.append(("id", str(value)))
    norm = normalize_text(_request_text(record))
    if norm:
        keys.append(("request", norm))
    return keys


def build_groups(records: list[dict[str, Any]]) -> list[list[int]]:
    """Transitively union records sharing group keys; returns sorted groups of record indices."""
    parent = list(range(len(records)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    node_to_index: dict[tuple[str, str], int] = {}
    for i, rec in enumerate(records):
        for key in record_group_keys(rec):
            if key in node_to_index:
                a, b = find(i), find(node_to_index[key])
                if a != b:
                    parent[max(a, b)] = min(a, b)
            else:
                node_to_index[key] = i

    grouped: dict[int, list[int]] = defaultdict(list)
    for i in range(len(records)):
        grouped[find(i)].append(i)
    return sorted((sorted(members) for members in grouped.values()), key=lambda g: g[0])


def assert_split_integrity(
    train: list[dict[str, Any]], valid: list[dict[str, Any]], *, total_records: int
) -> dict[str, bool]:
    """No group link key may appear on both sides; every record must stay in exactly one split."""
    train_keys: set[tuple[str, str]] = set()
    for rec in train:
        train_keys.update(record_group_keys(rec))
    for rec in valid:
        overlap = train_keys.intersection(record_group_keys(rec))
        if overlap:
            sample = min(overlap)
            raise ValueError(
                f"Split integrity violated: group key {sample!r} appears in both train and valid. "
                "Rebuild splits from a clean candidate set so linked groups stay whole."
            )
    return {
        "groups_disjoint": True,
        "records_partitioned": len(train) + len(valid) == total_records,
    }


def stratified_split(
    records: list[dict[str, Any]],
    *,
    valid_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministically split whole record groups, stratified by category where possible."""
    if not 0 < valid_ratio < 1:
        raise ValueError(
            f"valid_ratio must be strictly between 0 and 1 (got {valid_ratio}); "
            "pick a ratio such as 0.15 so both train and valid receive data."
        )
    groups = build_groups(records)

    by_cat: dict[str, list[list[dict[str, Any]]]] = defaultdict(list)
    for members in groups:
        category = str(records[members[0]].get("category", "general"))
        by_cat[category].append([records[i] for i in members])

    rng = random.Random(seed)
    train: list[dict[str, Any]] = []
    valid: list[dict[str, Any]] = []
    for cat in sorted(by_cat.keys()):
        bucket_groups = by_cat[cat]
        bucket_groups.sort(key=len, reverse=True)  # stable pre-shuffle order across runs
        rng.shuffle(bucket_groups)
        n_records = sum(len(g) for g in bucket_groups)
        n_valid_target = max(1, round(n_records * valid_ratio)) if n_records >= 4 else 0
        valid_count = 0
        for group in bucket_groups:
            if valid_count < n_valid_target:
                valid.extend(group)
                valid_count += len(group)
            else:
                train.extend(group)

    # Large families can overshoot every category quota at once. Return whole
    # groups to training while that moves us closer to the global target.
    target = round(len(records) * valid_ratio)
    if len(valid) > target:
        move = set()
        remaining = len(valid)
        groups = build_groups(valid)
        while groups and remaining > target:
            members = min(groups, key=lambda group: abs(remaining - len(group) - target))
            groups.remove(members)
            after = remaining - len(members)
            if after and abs(after - target) < abs(remaining - target):
                move.update(members)
                remaining = after
        train.extend(row for i, row in enumerate(valid) if i in move)
        valid = [row for i, row in enumerate(valid) if i not in move]

    if records and not valid and train:
        # Every category was too small for a valid target; move whole groups from
        # train so the validation split is never empty. Groups stay indivisible.
        train_groups = build_groups(train)
        smallest = min(train_groups, key=len)
        if len(smallest) == len(train):
            raise ValueError(
                "Split unusable: the records form a single linked group, so no whole group "
                "can move to valid without emptying train. Break the linkage "
                "(scenario_id/family_id/source_id/conversation_id/shared user_text) or "
                "supply more independent records."
            )
        moved = {id(train[i]) for i in smallest}
        valid = [rec for rec in train if id(rec) in moved]
        train = [rec for rec in train if id(rec) not in moved]

    if records and not train:
        raise ValueError(
            "Split unusable: every record landed in valid because the remaining groups are "
            "too large for the requested valid_ratio. Lower valid_ratio, generate more "
            "records, or shrink the linked groups (scenario_id/family_id/source_id/"
            "conversation_id/user_text)."
        )

    rng.shuffle(train)
    rng.shuffle(valid)
    return train, valid


def _write_chat_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps({"messages": rec["messages"]}, ensure_ascii=False) + "\n")


def _full_text(record: dict[str, Any]) -> str:
    messages = record.get("messages")
    if not isinstance(messages, list):
        return ""
    return "\n".join(str(msg.get("content", "")) for msg in messages if isinstance(msg, dict))


def _token_length_stats(
    records: list[dict[str, Any]], tokenizer: Callable[[str], Any] | None
) -> dict[str, Any] | None:
    if tokenizer is None:
        return None
    lengths = sorted(len(tokenizer(_full_text(rec))) for rec in records)
    if not lengths:
        return None
    return {
        "count": len(lengths),
        "min": lengths[0],
        "max": lengths[-1],
        "mean": round(sum(lengths) / len(lengths), 2),
        "p95": lengths[min(len(lengths) - 1, round(0.95 * (len(lengths) - 1)))],
    }


def _diversity(kept: list[dict[str, Any]]) -> dict[str, Any]:
    unique_texts = {normalize_text(_request_text(rec)) for rec in kept}
    unique_texts.discard("")
    categories = {str(rec.get("category", "general")) for rec in kept}
    return {
        "records": len(kept),
        "unique_user_texts": len(unique_texts),
        "categories": len(categories),
        "unique_text_ratio": round(len(unique_texts) / len(kept), 3) if kept else 0.0,
    }


def _write_dataset_html(path: Path, project: ProjectConfig, summary: dict[str, Any]) -> None:
    """Static, fully-escaped local HTML report; no external assets or network access."""
    e = html.escape

    def table(headers: list[str], rows: list[list[str]]) -> str:
        head = "".join(f"<th>{e(h)}</th>" for h in headers)
        body = "".join("<tr>" + "".join(f"<td>{e(c)}</td>" for c in row) + "</tr>" for row in rows)
        return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"

    parts = [
        "<!doctype html>",
        '<html lang="en"><head><meta charset="utf-8">',
        f"<title>Dataset quality: {e(project.name)}</title></head><body>",
        f"<h1>Dataset quality report: {e(project.name)}</h1>",
        (
            "<p>"
            f"seed={e(str(summary['seed']))} in={e(str(summary['total_in']))} "
            f"kept={e(str(summary['kept']))} train={e(str(summary['train']))} "
            f"valid={e(str(summary['valid']))}</p>"
        ),
        "<h2>Categories</h2>",
        table(["category", "count"], [[k, str(v)] for k, v in sorted(summary["categories"].items())]),
        "<h2>Diversity</h2>",
        table(["metric", "value"], [[k, str(v)] for k, v in summary["diversity"].items()]),
        "<h2>Split integrity</h2>",
        table(["check", "value"], [[k, str(v)] for k, v in summary["split_integrity"].items()]),
        table(["split", "records", "groups"], [
            ["train", str(summary["train"]), str(summary["groups"]["train"])],
            ["valid", str(summary["valid"]), str(summary["groups"]["valid"])],
        ]),
        "<h2>Rejection reasons</h2>",
        table(["reason", "count"], [[k, str(v)] for k, v in sorted(summary["rejects"].items())])
        or "<p>none</p>",
        "<h2>Rejection examples</h2>",
    ]
    for reason, examples in sorted(summary["reject_examples"].items()):
        parts.append(f"<h3>{e(reason)}</h3>")
        parts.append(
            table(["id", "text"], [[str(ex.get("id", "")), str(ex.get("text", ""))] for ex in examples])
        )
    parts.append("<h2>Token lengths</h2>")
    if summary["token_lengths"] is None:
        parts.append("<p>unavailable: no tokenizer supplied</p>")
    else:
        rows = [
            [split, str(stats["count"]), str(stats["min"]), str(stats["mean"]),
             str(stats["p95"]), str(stats["max"])]
            for split, stats in sorted(summary["token_lengths"].items())
            if stats is not None
        ]
        parts.append(
            table(["split", "count", "min", "mean", "p95", "max"], rows) if rows
            else "<p>unavailable: split received no records</p>"
        )
    parts.append("</body></html>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts), encoding="utf-8")


def filter_and_split(
    project: ProjectConfig,
    *,
    seed: int = 42,
    tokenizer: Callable[[str], Any] | None = None,
) -> dict[str, Any]:
    """Validate raw + seed records, apply the eval-leakage firewall, dedup, split whole groups,
    and write train/valid JSONL plus quality.json and dataset.html reports beside the data."""
    raw_path = project.data_dir / "raw.jsonl"
    seeds_dir = project.root / "seeds"

    inputs: list[dict[str, Any]] = []
    if seeds_dir.exists():
        for p in sorted(seeds_dir.glob("*.jsonl")):
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    inputs.append(json.loads(line))
    if raw_path.exists():
        for line in raw_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                inputs.append(json.loads(line))

    if not inputs:
        raise FileNotFoundError(
            f"No input records found in {raw_path} or {seeds_dir}. Run `make generate PROJECT={project.name}` first."
        )

    schema = load_schema(project)
    invariant_fn = load_invariant_checker(project)
    require_json = bool(project.dataset.get("require_json", True))

    leakage_patterns = project.eval_cfg.get("leakage_paths", [])
    threshold = float(project.eval_cfg.get("leakage_jaccard_threshold", 0.8))
    firewall = LeakageFirewall.from_patterns(
        leakage_patterns,
        base_dir=project.root,
        jaccard_threshold=threshold,
    )

    kept: list[dict[str, Any]] = []
    conversations: dict[str, list[tuple[str, dict[str, Any]]]] = defaultdict(list)
    rejects: Counter[str] = Counter()
    reject_examples: dict[str, list[dict[str, str]]] = defaultdict(list)

    def reject(rec: dict[str, Any], reason_key: str) -> None:
        rejects[reason_key] += 1
        if len(reject_examples[reason_key]) < MAX_REJECT_EXAMPLES:
            reject_examples[reason_key].append(
                {"id": str(rec.get("id", "")), "text": _request_text(rec)[:200]}
            )

    for rec in inputs:
        request_text = _request_text(rec)

        if firewall.check_family(rec.get("family_id")):
            reject(rec, "heldout_family")
            continue

        # Check every user-facing surface: a benign user_text must not smuggle a
        # held-out prompt hidden in the actual user messages.
        user_texts = [*_user_message_texts(rec)]
        if isinstance(rec.get("user_text"), str):
            user_texts.append(rec["user_text"])
        if any(firewall.check(text)[0] for text in user_texts):
            reject(rec, "eval_leakage")
            continue

        dedup_keys = conversation_dedup_keys(rec)
        if dedup_keys is not None:
            input_key, label_key = dedup_keys
        else:
            input_key = label_key = normalize_text(request_text)
        ok, reason, norm = validate_record(
            rec,
            schema=schema,
            invariant_fn=invariant_fn,
            require_json=require_json,
        )
        if not ok or norm is None:
            reject(rec, reason.split(":")[0])
            continue

        conversations[input_key].append((label_key, norm))

    for candidates in conversations.values():
        if len({label for label, _ in candidates}) > 1:
            for _, record in candidates:
                reject(record, "label_conflict")
            continue
        kept.append(candidates[0][1])
        for _, record in candidates[1:]:
            reject(record, "duplicate")

    if not kept:
        raise RuntimeError(f"All {len(inputs)} records were rejected: {dict(rejects)}")

    valid_ratio = float(project.dataset.get("valid_ratio", 0.15))
    train, valid = stratified_split(kept, valid_ratio=valid_ratio, seed=seed)
    integrity = assert_split_integrity(train, valid, total_records=len(kept))

    all_groups = build_groups(kept)
    train_index = {id(rec) for rec in train}
    groups_train = sum(1 for members in all_groups if id(kept[members[0]]) in train_index)
    processed_dir = project.data_dir / "processed"
    _write_chat_jsonl(processed_dir / "train.jsonl", train)
    _write_chat_jsonl(processed_dir / "valid.jsonl", valid)

    token_lengths = (
        {
            "train": _token_length_stats(train, tokenizer),
            "valid": _token_length_stats(valid, tokenizer),
        }
        if tokenizer is not None
        else None
    )

    summary = {
        "seed": seed,
        "total_in": len(inputs),
        "kept": len(kept),
        "train": len(train),
        "valid": len(valid),
        "eval_guarded_texts": len(firewall.exact),
        "heldout_family_ids": len(firewall.family_ids),
        "rejects": dict(rejects),
        "reject_examples": dict(reject_examples),
        "categories": dict(Counter(r.get("category", "general") for r in kept)),
        "diversity": _diversity(kept),
        "groups": {
            "total": len(all_groups),
            "train": groups_train,
            "valid": len(all_groups) - groups_train,
            "largest": max((len(m) for m in all_groups), default=0),
        },
        "split_integrity": {**integrity, "num_groups": len(all_groups)},
        "token_lengths": token_lengths,
        "tokenizer": "supplied" if tokenizer is not None else None,
        "processed_dir": str(processed_dir),
    }
    (processed_dir / "filter_report.json").write_text(json.dumps(summary, indent=2) + "\n")
    (project.data_dir / "quality.json").write_text(json.dumps(summary, indent=2) + "\n")
    _write_dataset_html(project.data_dir / "dataset.html", project, summary)
    print(
        f"[filter] in={summary['total_in']} kept={summary['kept']} "
        f"(train={summary['train']}, valid={summary['valid']}) "
        f"guarded_eval_texts={summary['eval_guarded_texts']} rejects={summary['rejects']}"
    )
    return summary