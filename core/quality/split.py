from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from core.config import ProjectConfig
from core.quality.leakage import LeakageFirewall, normalize_text
from core.quality.validate import load_invariant_checker, load_schema, validate_record


def stratified_split(
    records: list[dict[str, Any]],
    *,
    valid_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rng = random.Random(seed)
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_cat[str(rec.get("category", "general"))].append(rec)

    train: list[dict[str, Any]] = []
    valid: list[dict[str, Any]] = []
    for cat in sorted(by_cat.keys()):
        bucket = list(by_cat[cat])
        rng.shuffle(bucket)
        n_valid = max(1, round(len(bucket) * valid_ratio)) if len(bucket) >= 4 else 0
        valid.extend(bucket[:n_valid])
        train.extend(bucket[n_valid:])

    rng.shuffle(train)
    rng.shuffle(valid)
    return train, valid


def _write_chat_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps({"messages": rec["messages"]}, ensure_ascii=False) + "\n")


def filter_and_split(project: ProjectConfig, *, seed: int = 42) -> dict[str, Any]:
    """Validate raw + seed records, apply eval-leakage firewall, dedup, and write train/valid JSONL."""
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
    seen_prompts: set[str] = set()
    rejects: Counter[str] = Counter()

    for rec in inputs:
        user_text = rec.get("user_text") or rec.get("messages", [{}])[-2].get("content", "")
        leaked, _ = firewall.check(user_text)
        if leaked:
            rejects["eval_leakage"] += 1
            continue

        dedup_key = normalize_text(rec.get("messages", [{}])[-2].get("content", ""))
        if dedup_key and dedup_key in seen_prompts:
            rejects["duplicate"] += 1
            continue

        ok, reason, norm = validate_record(
            rec,
            schema=schema,
            invariant_fn=invariant_fn,
            require_json=require_json,
        )
        if not ok or norm is None:
            rejects[reason.split(":")[0]] += 1
            continue

        if dedup_key:
            seen_prompts.add(dedup_key)
        kept.append(norm)

    if not kept:
        raise RuntimeError(f"All {len(inputs)} records were rejected: {dict(rejects)}")

    valid_ratio = float(project.dataset.get("valid_ratio", 0.15))
    train, valid = stratified_split(kept, valid_ratio=valid_ratio, seed=seed)

    processed_dir = project.data_dir / "processed"
    _write_chat_jsonl(processed_dir / "train.jsonl", train)
    _write_chat_jsonl(processed_dir / "valid.jsonl", valid)

    summary = {
        "total_in": len(inputs),
        "kept": len(kept),
        "train": len(train),
        "valid": len(valid),
        "eval_guarded_texts": len(firewall.exact),
        "rejects": dict(rejects),
        "categories": dict(Counter(r.get("category", "general") for r in kept)),
        "processed_dir": str(processed_dir),
    }
    (processed_dir / "filter_report.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        f"[filter] in={summary['total_in']} kept={summary['kept']} "
        f"(train={summary['train']}, valid={summary['valid']}) "
        f"guarded_eval_texts={summary['eval_guarded_texts']} rejects={summary['rejects']}"
    )
    return summary
