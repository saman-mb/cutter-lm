from __future__ import annotations

from typing import Any


def check_sample(record: dict[str, Any], parsed_output: dict[str, Any]) -> tuple[bool, str]:
    """Return (True, 'ok') if the teacher output satisfies project invariants."""
    if not parsed_output.get("intent"):
        return False, "missing_intent"
    return True, "ok"
