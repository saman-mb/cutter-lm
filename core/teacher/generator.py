"""Resumable, deduplicated synthetic dataset generation from a local teacher.

``generate_dataset`` keeps its historical signature and raw JSONL record shape
(``id``/``category``/``user_text``/``messages``/``meta``, plus ``family_id``;
mergeable by ``core.quality.imports``), but each record's ``id`` is now the
content id (:func:`core.manifests.stable_id` over the normalized student
messages, the teacher prompts, any scenario context and the nonsecret
model/sampling config). That id is the dedup key: identical normalized requests
are dropped before the teacher is called, both within one run and across
resumed runs reading the existing ``raw.jsonl``.

Artifacts written under ``project.data_dir``:
    raw.jsonl                 accepted records, appended with recovery of a
                              trailing incomplete line left by an interruption
    generation_progress.json  accepted/rejected/duplicate/error counts
    raw.manifest.json         dataset manifest (checksums of raw.jsonl)

The request loop is bounded: at most ``workers`` teacher calls are in flight and
a single writer owns ``raw.jsonl``. Nothing here sleeps or polls for work; the
only waiting is the client's capped retry backoff.
"""

from __future__ import annotations

import importlib.util
import inspect
import json
import re
import sys
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, NamedTuple

from core.config import ProjectConfig
from core.manifests import stable_id, write_manifest
from core.quality.validate import load_invariant_checker, load_schema, validate_record
from core.teacher.client import TeacherClient

RAW_FILENAME = "raw.jsonl"
PROGRESS_FILENAME = "generation_progress.json"
MANIFEST_FILENAME = "raw.manifest.json"

# Bound the error samples kept in the progress JSON so a broken teacher cannot
# grow the file without limit.
ERROR_SAMPLE_LIMIT = 10

_WHITESPACE_RE = re.compile(r"\s+")


def _normalize_text(value: Any) -> str:
    """Whitespace-insensitive text form used for request dedup keys."""
    return _WHITESPACE_RE.sub(" ", str(value or "")).strip()


def _normalize_messages(messages: Any) -> list[dict[str, str]]:
    """Normalized ``[{role, content}, ...]`` used for content ids only."""
    normalized: list[dict[str, str]] = []
    for turn in messages or []:
        if not isinstance(turn, dict):
            continue
        role = str(turn.get("role", "user"))
        content = _normalize_text(turn.get("content"))
        if not content:
            continue
        normalized.append({"role": role, "content": content})
    return normalized


def _load_scenario_module(project: ProjectConfig) -> Any:
    mod_path = project.root / "generators" / "scenarios.py"
    if not mod_path.exists():
        raise FileNotFoundError(f"Scenario generator not found: {mod_path}")
    spec = importlib.util.spec_from_file_location(f"{project.name}_scenarios", mod_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load scenario generator module: {mod_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _sample_scenarios(
    project: ProjectConfig,
    count: int,
    *,
    seed: int,
    categories: list[str] | None,
) -> list[dict[str, Any]]:
    mod = _load_scenario_module(project)
    sig = inspect.signature(mod.sample_scenarios)
    if categories and "categories" in sig.parameters:
        return mod.sample_scenarios(count=count, seed=seed, project=project, categories=categories)
    scenarios = mod.sample_scenarios(count=count, seed=seed, project=project)
    if categories:
        allowed = set(categories)
        scenarios = [s for s in scenarios if s.get("category") in allowed]
    return scenarios


class _ExistingRaw:
    """Line count of ``raw.jsonl`` plus the content ids it already covers."""

    def __init__(
        self,
        line_count: int,
        ids: set[str],
        *,
        recovered_partial_lines: int = 0,
        corrupt_lines: int = 0,
    ) -> None:
        self.line_count = line_count
        self.ids = ids
        self.recovered_partial_lines = recovered_partial_lines
        self.corrupt_lines = corrupt_lines


class _Outcome(NamedTuple):
    """Result of one scenario: ``accepted`` records carry ``record``, others a reason."""

    kind: str
    reason: str | None = None
    record: dict[str, Any] | None = None
    error: str | None = None


def _load_existing_raw(raw_path: Path, *, resume: bool) -> _ExistingRaw:
    """Read existing records, repairing a trailing incomplete line in place.

    An interrupted append leaves a final line without its newline. If that tail
    is still valid JSON the record is preserved and only the missing newline
    separator is appended; otherwise the invalid partial tail is truncated away
    (it was never durably written) and reported so the resume is auditable.
    Neither repair rewrites earlier bytes. Complete lines that fail to parse
    are preserved as-is and only excluded from the dedup index.
    """
    if not raw_path.exists():
        return _ExistingRaw(0, set())

    data = raw_path.read_bytes()
    recovered = 0
    if data and not data.endswith(b"\n"):
        cut = data.rfind(b"\n") + 1  # 0 when the whole file is one partial line
        tail = data[cut:]
        try:
            json.loads(tail.decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            with raw_path.open("r+b") as fh:
                fh.truncate(cut)
            recovered = len(tail)
        else:
            with raw_path.open("ab") as fh:
                fh.write(b"\n")
        data = raw_path.read_bytes()

    lines = 0
    ids: set[str] = set()
    corrupt = 0
    for line in data.decode("utf-8", "replace").splitlines():
        if not line.strip():
            continue
        lines += 1
        if not resume:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            corrupt += 1
            continue
        if isinstance(record, dict) and record.get("id"):
            ids.add(str(record["id"]))
    return _ExistingRaw(
        lines,
        ids,
        recovered_partial_lines=recovered,
        corrupt_lines=corrupt,
    )


def _content_payload(scenario: dict[str, Any], *, model: str, temperature: float, max_tokens: int) -> dict[str, Any]:
    """Dedup identity: normalized prompts, student messages, context and model config.

    Deliberately excludes anything secret (base URL, API keys) so the same
    request keeps the same id across machines and gateways.
    """
    return {
        "prompts": _normalize_messages(scenario.get("teacher_messages")),
        "messages": _normalize_messages(
            [
                {"role": "system", "content": scenario.get("student_system", "")},
                {"role": "user", "content": scenario.get("student_user", "")},
            ]
        ),
        "context": scenario.get("context"),
        "model": model,
        "sampling": {"temperature": temperature, "max_tokens": max_tokens},
    }


def _build_record(
    scenario: dict[str, Any],
    *,
    content_id: str,
    reply: str,
    model: str,
) -> dict[str, Any]:
    """Assemble a raw record in the shape ``core.quality.imports`` preserves."""
    meta: dict[str, Any] = {"teacher_model": model}
    scenario_meta = scenario.get("meta")
    if isinstance(scenario_meta, dict):
        meta.update(scenario_meta)
    if scenario.get("context") is not None:
        meta["context"] = scenario["context"]
    if scenario.get("id") is not None:
        meta["scenario_id"] = str(scenario["id"])

    family_id = scenario.get("family_id") or scenario.get("id") or content_id
    return {
        "id": content_id,
        "category": str(scenario.get("category", "general")),
        # family_id groups scenarios that belong together; without one, the
        # record's own content id is its family.
        "family_id": str(family_id),
        "user_text": str(scenario.get("user_text", "")),
        "messages": [
            {"role": "system", "content": scenario.get("student_system", "")},
            {"role": "user", "content": scenario.get("student_user", "")},
            {"role": "assistant", "content": reply},
        ],
        "meta": meta,
    }


def _progress_path(project: ProjectConfig) -> Path:
    return project.data_dir / PROGRESS_FILENAME


def _manifest_path(project: ProjectConfig) -> Path:
    return project.data_dir / MANIFEST_FILENAME


def generate_dataset(
    project: ProjectConfig,
    count: int,
    *,
    seed: int = 42,
    workers: int = 4,
    resume: bool = True,
    categories: list[str] | None = None,
) -> Path:
    """Generate synthetic training JSONL via a local teacher with checkpointing.

    Returns the path to ``raw.jsonl``. Accepted records are validated with the
    project's schema/invariants, deduplicated by content id before any teacher
    call, and reported in ``generation_progress.json`` plus a dataset manifest.
    """
    project.data_dir.mkdir(parents=True, exist_ok=True)
    raw_path = project.data_dir / RAW_FILENAME

    existing = _load_existing_raw(raw_path, resume=resume)
    if existing.recovered_partial_lines:
        print(
            f"[generate] recovered from interruption: dropped {existing.recovered_partial_lines} "
            "byte(s) of incomplete trailing line from "
            f"{raw_path}"
        )

    scenarios = _sample_scenarios(project, count, seed=seed, categories=categories)

    tcfg = project.teacher
    client = TeacherClient(
        base_url=tcfg.get("base_url") or None,
        model=tcfg.get("model", "auto"),
        timeout=float(tcfg.get("timeout", 90.0)),
        temperature=float(tcfg.get("temperature", 0.2)),
        max_tokens=int(tcfg.get("max_tokens", 384)),
    )
    model = client.resolve_model()

    schema = load_schema(project)
    invariant_fn = load_invariant_checker(project)
    require_json = bool(project.dataset.get("require_json", True))

    accepted_count = 0
    rejected_count = 0
    duplicate_count = 0
    error_count = 0
    reject_reasons: Counter[str] = Counter()
    error_samples: list[str] = []

    plan: list[tuple[dict[str, Any], str]] = []
    seen = set(existing.ids)
    for scenario in scenarios:
        payload = _content_payload(
            scenario,
            model=model,
            temperature=client.temperature,
            max_tokens=client.max_tokens,
        )
        content_id = stable_id(payload)
        if content_id in seen:
            duplicate_count += 1
            continue
        # Claim the id now so scenarios that normalize to the same request in
        # this batch never reach the teacher twice.
        seen.add(content_id)
        plan.append((scenario, content_id))

    if plan:
        print(
            f"[generate] teacher={model} @ {client.safe_base_url()} · "
            f"pending={len(plan)}/{len(scenarios)} (already present={len(existing.ids)})"
        )

    total_records = existing.line_count
    max_workers = max(1, int(workers))

    def _run_one(item: tuple[dict[str, Any], str]) -> _Outcome:
        """Teacher call plus project validation for one planned scenario."""
        scenario, content_id = item
        try:
            # The teacher sees the scenario prompts verbatim; normalization is
            # for dedup keys only.
            reply = client.complete(scenario.get("teacher_messages", []))
        except Exception as exc:  # noqa: BLE001 - one bad request must not stop the run
            return _Outcome(kind="error", error=f"{type(exc).__name__}: {exc}")
        record = _build_record(scenario, content_id=content_id, reply=reply, model=model)
        ok, reason, normalized = validate_record(
            record,
            schema=schema,
            invariant_fn=invariant_fn,
            require_json=require_json,
        )
        if not ok or normalized is None:
            return _Outcome(kind="rejected", reason=reason.split(":")[0])
        return _Outcome(kind="accepted", record=normalized)

    # Single writer, bounded in-flight window: results are consumed as soon as
    # one teacher call finishes, so nothing accumulates in memory unboundedly.
    with raw_path.open("a", encoding="utf-8") as fh, ThreadPoolExecutor(max_workers=max_workers) as pool:
        remaining = iter(plan)
        in_flight: set[Any] = set()
        processed = 0
        total = len(plan)

        while True:
            while len(in_flight) < max_workers:
                try:
                    item = next(remaining)
                except StopIteration:
                    break
                in_flight.add(pool.submit(_run_one, item))
            if not in_flight:
                break
            done, in_flight = wait(in_flight, return_when=FIRST_COMPLETED)
            for future in done:
                outcome = future.result()
                processed += 1
                if outcome.kind == "accepted" and outcome.record is not None:
                    fh.write(json.dumps(outcome.record, ensure_ascii=False) + "\n")
                    fh.flush()
                    total_records += 1
                    accepted_count += 1
                elif outcome.kind == "rejected":
                    rejected_count += 1
                    reject_reasons[str(outcome.reason)] += 1
                elif outcome.kind == "error":
                    error_count += 1
                    if len(error_samples) < ERROR_SAMPLE_LIMIT:
                        error_samples.append(str(outcome.error))
                if processed % 50 == 0 or processed == total:
                    print(
                        f"[generate] progress {processed}/{total} "
                        f"(accepted={accepted_count}, rejected={rejected_count}, "
                        f"duplicate={duplicate_count}, error={error_count})"
                    )

    progress = {
        "project": project.name,
        "seed": seed,
        "categories": categories or [],
        "requested": count,
        "scenarios": len(scenarios),
        "pending": len(plan),
        "teacher_model": model,
        "teacher_base_url": client.safe_base_url(),
        "resumed_existing_records": len(existing.ids),
        "recovered_partial_lines": existing.recovered_partial_lines,
        "corrupt_lines": existing.corrupt_lines,
        "accepted": accepted_count,
        "rejected": rejected_count,
        "duplicate": duplicate_count,
        "error": error_count,
        "reject_reasons": dict(reject_reasons),
        "errors": error_samples,
        "total_records": total_records,
        "raw_path": str(raw_path),
        "updated_at": datetime.now(UTC).isoformat(),
    }
    progress_path = _progress_path(project)
    progress_path.write_text(json.dumps(progress, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    manifest_path = write_manifest(
        _manifest_path(project),
        "dataset",
        {
            "project": project.name,
            "records": total_records,
            "seed": seed,
            "categories": categories or [],
            "teacher_model": model,
            "counts": {
                "accepted": accepted_count,
                "rejected": rejected_count,
                "duplicate": duplicate_count,
                "error": error_count,
            },
        },
        [RAW_FILENAME],
        base_dir=project.data_dir,
    )

    print(
        f"[generate] done: {accepted_count} accepted, {rejected_count} rejected, "
        f"{duplicate_count} duplicate, {error_count} error -> {total_records} rows in {raw_path}"
    )
    print(f"[generate] progress={progress_path.name} manifest={manifest_path.name}")
    return raw_path