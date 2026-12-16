from __future__ import annotations

import importlib.util
import json
import re
import sys
from collections.abc import Callable
from typing import Any

import jsonschema

from core.config import ProjectConfig

FENCE_RE = re.compile(r"^```[a-zA-Z]*\s*|\s*```$")

ALLOWED_MESSAGE_ROLES: frozenset[str] = frozenset({"system", "user", "assistant"})


def extract_json_object(raw: str) -> tuple[dict[str, Any] | None, str | None]:
    """Strip markdown fences and parse a single strict JSON object."""
    cleaned = FENCE_RE.sub("", raw.strip()).strip()
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        return None, f"invalid_json: {exc.msg}"
    if not isinstance(parsed, dict):
        return None, "expected_json_object"
    return parsed, None


def load_invariant_checker(project: ProjectConfig) -> Callable[[dict[str, Any], dict[str, Any]], tuple[bool, str]] | None:
    inv_path = project.root / "invariants.py"
    if not inv_path.exists():
        return None
    spec = importlib.util.spec_from_file_location(f"{project.name}_invariants", inv_path)
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return getattr(mod, "check_sample", None)


def validate_record(
    record: dict[str, Any],
    *,
    schema: dict[str, Any] | None = None,
    invariant_fn: Callable[[dict[str, Any], dict[str, Any]], tuple[bool, str]] | None = None,
    require_json: bool = True,
) -> tuple[bool, str, dict[str, Any] | None]:
    """Validate one raw record against schema + domain invariants.

    Returns (ok, reason, normalized_record).
    """
    messages = record.get("messages")
    if not isinstance(messages, list) or len(messages) < 2:
        return False, "missing_messages", None
    # Structural pass: every turn must be a dict with a known role and nonempty
    # string content, so malformed records are rejected instead of crashing.
    for msg in messages:
        if not isinstance(msg, dict):
            return False, "invalid_message", None
        if msg.get("role") not in ALLOWED_MESSAGE_ROLES:
            return False, "invalid_role", None
        content = msg.get("content")
        if not isinstance(content, str) or not content.strip():
            if msg is messages[-1]:
                return False, "empty_assistant_content", None
            return False, "empty_message_content", None
    assistant_msg = messages[-1]
    if assistant_msg.get("role") != "assistant":
        return False, "last_message_not_assistant", None
    raw_content = str(assistant_msg["content"]).strip()

    parsed: dict[str, Any] | None = None
    if require_json:
        parsed, err = extract_json_object(raw_content)
        if err or parsed is None:
            return False, err or "invalid_json", None
        if schema is not None:
            try:
                jsonschema.validate(instance=parsed, schema=schema)
            except jsonschema.ValidationError as exc:
                return False, f"schema_error: {exc.message}", None
        # Canonicalize compact JSON for clean, consistent student targets
        normalized_content = json.dumps(parsed, ensure_ascii=False, separators=(",", ":"))
    else:
        normalized_content = raw_content

    if invariant_fn is not None and parsed is not None:
        ok, reason = invariant_fn(record, parsed)
        if not ok:
            return False, f"invariant: {reason}", None

    out = dict(record)
    out["messages"] = [*messages[:-1], {"role": "assistant", "content": normalized_content}]
    return True, "ok", out


def load_schema(project: ProjectConfig) -> dict[str, Any] | None:
    schema_ref = project.dataset.get("schema_path")
    if not schema_ref:
        return None
    path = project.resolve_path(schema_ref)
    if not path.exists():
        raise FileNotFoundError(f"Configured schema_path not found: {path}")
    return json.loads(path.read_text())
