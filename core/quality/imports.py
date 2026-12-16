"""Normalize user-supplied datasets into the project's raw chat JSONL.

Supported sources: CSV pairs, JSONL pairs (input/output-style columns), JSONL
chat messages, feedback prompt/correction rows, and explicit Hugging Face
datasets (``format='hf'``, which lazily imports the optional ``datasets``
package). Imports are validated with the project's schema/invariants via
``validate_record`` and merged all-or-nothing into ``raw.jsonl`` alongside
existing synthetic records. Re-imports are deduplicated by message content.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from core.config import ProjectConfig
from core.quality.validate import load_invariant_checker, load_schema, validate_record

PREVIEW_LIMIT = 5
ERROR_REPORT_LIMIT = 10

INPUT_KEY_ALIASES = ("input", "prompt", "instruction", "question", "user", "text")
OUTPUT_KEY_ALIASES = ("output", "correction", "response", "completion", "answer")
SPECIAL_ROW_KEYS = frozenset({"messages", "system", "category", "id", "user_text", "meta"})
PRESERVED_ROW_KEYS = ("family_id", "conversation_id", "source_id")

SUPPORTED_FORMATS = ("csv", "jsonl", "hf")


class ImportRowError(RuntimeError):
    """Raised when one or more source rows fail normalization or validation."""

    def __init__(self, source: str, errors: list[dict[str, Any]]):
        self.source = source
        self.errors = errors
        shown = "; ".join(f"row {e['row']}: {e['reason']}" for e in errors[:ERROR_REPORT_LIMIT])
        overflow = len(errors) - ERROR_REPORT_LIMIT
        suffix = f" (+{overflow} more)" if overflow > 0 else ""
        super().__init__(f"{len(errors)} invalid row(s) in {source}: {shown}{suffix}")


def _detect_format(source: Any) -> str:
    path = Path(str(source)).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Import source not found: {path}. Remote/HF datasets require format='hf'.")
    suffix = path.suffix.lower()
    if suffix in {".csv", ".tsv"}:
        return "csv"
    if suffix in {".jsonl", ".ndjson", ".json"}:
        return "jsonl"
    with path.open(encoding="utf-8-sig") as fh:
        for line in fh:
            if line.strip():
                return "jsonl" if line.lstrip().startswith(("{", "[")) else "csv"
    raise ValueError(f"Cannot detect import format for empty file: {path}")


def _first_key(item: dict[str, Any], keys: tuple[str, ...]) -> Any:
    for key in keys:
        if key in item and item[key] is not None:
            return item[key]
    return None


def _coerce_text(value: Any, *, field: str) -> str:
    if isinstance(value, str):
        text = value
    elif isinstance(value, (dict, list)):
        text = json.dumps(value, ensure_ascii=False)
    else:
        text = str(value)
    if not text.strip():
        raise _RowError(f"empty {field}")
    return text


class _RowError(ValueError):
    """Internal marker for a per-row normalization failure."""


def _normalize_row(
    project: ProjectConfig,
    *,
    fmt: str,
    source: str,
    row_no: int,
    item: dict[str, Any],
    input_column: str,
    output_column: str,
    split: str,
) -> dict[str, Any]:
    consumed: set[str] = {"system", "category", "id", "user_text", "meta", *PRESERVED_ROW_KEYS}

    messages = item.get("messages")
    if messages is not None:
        consumed.add("messages")
        if not isinstance(messages, list) or len(messages) < 2:
            raise _RowError("messages must be a list of at least 2 turns")
        norm_messages: list[dict[str, Any]] = []
        for i, turn in enumerate(messages):
            if not isinstance(turn, dict) or "role" not in turn or "content" not in turn:
                raise _RowError(f"messages[{i}] must be an object with role and content")
            content = turn["content"]
            if isinstance(content, (dict, list)):
                content = json.dumps(content, ensure_ascii=False)
            elif not isinstance(content, str):
                content = str(content)
            norm_messages.append({"role": str(turn["role"]), "content": content})
    else:
        raw_input = _first_key(item, (input_column, *INPUT_KEY_ALIASES))
        raw_output = _first_key(item, (output_column, *OUTPUT_KEY_ALIASES))
        if raw_input is None:
            raise _RowError(f"missing input (no {'/'.join((input_column, *INPUT_KEY_ALIASES))} key)")
        if raw_output is None:
            raise _RowError(f"missing output (no {'/'.join((output_column, *OUTPUT_KEY_ALIASES))} key)")
        consumed.update(str(k) for k in (input_column, *INPUT_KEY_ALIASES, output_column, *OUTPUT_KEY_ALIASES) if k in item)
        user_text = _coerce_text(raw_input, field="input")
        assistant_text = _coerce_text(raw_output, field="output")
        system = item.get("system")
        prefix = [{"role": "system", "content": str(system)}] if system not in (None, "") else []
        norm_messages = [
            *prefix,
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": assistant_text},
        ]

    record: dict[str, Any] = {
        "category": str(item.get("category") or "general"),
        "messages": norm_messages,
        "split": split,
    }
    if item.get("id") is not None:
        record["id"] = str(item["id"])
    user_text = item.get("user_text")
    if user_text in (None, ""):
        user_text = next(
            (m["content"] for m in reversed(norm_messages) if m["role"] == "user"),
            "",
        )
    record["user_text"] = str(user_text)
    for field in PRESERVED_ROW_KEYS:
        if item.get(field) is not None:
            record[field] = str(item[field])

    meta: dict[str, Any] = dict(item["meta"]) if isinstance(item.get("meta"), dict) else {}
    meta["source"] = source
    meta["format"] = fmt
    meta["imported_row"] = row_no
    leftover = {k: v for k, v in item.items() if k not in consumed and k not in SPECIAL_ROW_KEYS}
    meta.update(leftover)
    record["meta"] = meta

    if "id" not in record:
        digest = hashlib.sha256(
            json.dumps(norm_messages, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        ).hexdigest()[:16]
        record["id"] = f"{project.name}_imp_{digest}"
    return record


def _iter_csv_rows(path: Path, input_column: str, output_column: str) -> Iterator[tuple[int, dict[str, Any]]]:
    delimiter = "\t" if path.suffix.lower() == ".tsv" else ","
    with path.open(newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh, delimiter=delimiter)
        fieldnames = reader.fieldnames or []
        missing = [c for c in (input_column, output_column) if c not in fieldnames]
        if missing:
            raise ValueError(
                f"CSV {path} is missing required column(s): {', '.join(missing)}. "
                f"Found: {', '.join(fieldnames)}. Pass input_column/output_column to override."
            )
        for row_no, row in enumerate(reader, start=1):
            yield row_no, {k: v for k, v in row.items() if k is not None}


def _iter_jsonl_rows(path: Path) -> Iterator[tuple[int, dict[str, Any]]]:
    for row_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            parsed = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ImportRowError(str(path), [{"row": row_no, "reason": f"invalid_json: {exc.msg}"}]) from exc
        if not isinstance(parsed, dict):
            raise ImportRowError(str(path), [{"row": row_no, "reason": "expected_json_object"}])
        yield row_no, parsed


def _load_hf_rows(name: str, split: str) -> list[dict[str, Any]]:
    try:
        import datasets
    except ImportError as exc:
        raise ImportError("format='hf' requires the optional 'datasets' package (pip install datasets)") from exc
    data = datasets.load_dataset(name)
    if isinstance(data, dict):  # DatasetDict
        # Exact-split lookup only: silently falling back to another split
        # would import the wrong data (e.g. default 'train' on a test-only dataset).
        if split not in data:
            raise ValueError(
                f"HF dataset {name!r} has no split {split!r}; available splits: {sorted(data)}. "
                f"Pass one of them as split=."
            )
        table = data[split]
    else:
        table = data
    rows: list[dict[str, Any]] = []
    for row in table:
        if not isinstance(row, dict):
            raise TypeError(f"HF dataset {name!r} yielded a non-object row: {type(row).__name__}")
        rows.append(dict(row))
    return rows


def _content_key(record: dict[str, Any]) -> str:
    return json.dumps(record.get("messages"), ensure_ascii=False, separators=(",", ":"))


def import_dataset(
    project: ProjectConfig,
    source: Any,
    *,
    format: str = "auto",
    input_column: str = "input",
    output_column: str = "output",
    preview: bool = False,
    split: str = "train",
) -> dict[str, Any]:
    """Normalize a user dataset into ``project.data_dir/raw.jsonl``.

    Validates every row with the project's schema/invariants via
    ``validate_record``. Any invalid row aborts the merge (all-or-nothing)
    with actionable per-row errors. Re-imports are deduplicated by message
    content. ``preview=True`` reports counts without writing anything.
    """
    if format == "auto":
        fmt = _detect_format(source)
    elif format in SUPPORTED_FORMATS:
        fmt = format
    else:
        raise ValueError(f"Unsupported import format: {format!r}. Use one of {SUPPORTED_FORMATS} or 'auto'.")

    source_label = str(source)
    if fmt == "hf":
        raw_rows: list[tuple[int, dict[str, Any]]] = list(enumerate(_load_hf_rows(source_label, split), start=1))
    else:
        path = Path(source_label).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"Import source not found: {path}")
        row_iter = _iter_csv_rows(path, input_column, output_column) if fmt == "csv" else _iter_jsonl_rows(path)
        raw_rows = list(row_iter)

    schema = load_schema(project)
    invariant_fn = load_invariant_checker(project)
    require_json = bool(project.dataset.get("require_json", True))

    records: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    for row_no, item in raw_rows:
        try:
            record = _normalize_row(
                project,
                fmt=fmt,
                source=source_label,
                row_no=row_no,
                item=item,
                input_column=input_column,
                output_column=output_column,
                split=split,
            )
        except _RowError as exc:
            errors.append({"row": row_no, "reason": str(exc)})
            continue
        ok, reason, norm = validate_record(
            record,
            schema=schema,
            invariant_fn=invariant_fn,
            require_json=require_json,
        )
        if not ok or norm is None:
            errors.append({"row": row_no, "reason": reason})
            continue
        records.append(norm)

    if errors and not preview:
        # preview mode reports errors in the result without writing or raising
        raise ImportRowError(source_label, errors)

    raw_path = project.data_dir / "raw.jsonl"
    existing_keys: set[str] = set()
    existing_lines: list[str] = []
    if raw_path.exists():
        for line in raw_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            existing_lines.append(line)
            try:
                existing_keys.add(_content_key(json.loads(line)))
            except json.JSONDecodeError:
                continue

    new_records: list[dict[str, Any]] = []
    duplicates = 0
    for record in records:
        key = _content_key(record)
        if key in existing_keys:
            duplicates += 1
            continue
        existing_keys.add(key)
        new_records.append(record)

    written = False
    if not preview and new_records:
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = raw_path.with_suffix(raw_path.suffix + ".tmp")
        with tmp_path.open("w", encoding="utf-8") as fh:
            for line in existing_lines:
                fh.write(line + "\n")
            for record in new_records:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        os.replace(tmp_path, raw_path)
        written = True

    result: dict[str, Any] = {
        "source": source_label,
        "format": fmt,
        "split": split,
        "rows": len(raw_rows),
        "imported": len(new_records),
        "duplicates": duplicates,
        "errors": errors,
        "existing_records": len(existing_lines),
        "total_records": len(existing_lines) + len(new_records),
        "path": str(raw_path),
        "written": written,
    }
    if preview:
        result["preview"] = [
            {
                "id": rec["id"],
                "category": rec.get("category", "general"),
                "user_text": rec["user_text"][:200],
                "messages_count": len(rec["messages"]),
            }
            for rec in records[:PREVIEW_LIMIT]
        ]
    return result