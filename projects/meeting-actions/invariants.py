from __future__ import annotations

from typing import Any


def check_sample(record: dict[str, Any], parsed: dict[str, Any]) -> tuple[bool, str]:
    """Enforce the meeting-actions contract: actions array shape and owners."""
    has_actions = parsed.get("has_actions")
    if not isinstance(has_actions, bool):
        return False, f"has_actions_not_bool:{has_actions!r}"

    actions = parsed.get("actions")
    if not isinstance(actions, list):
        return False, "actions_not_array"

    if has_actions and not actions:
        return False, "has_actions_but_empty_list"
    if not has_actions and actions:
        return False, f"no_actions_but_list_has_{len(actions)}"

    for index, action in enumerate(actions):
        if not isinstance(action, dict):
            return False, f"action_not_object:{index}"
        if len(str(action.get("task", "")).strip()) < 3:
            return False, f"action_missing_task:{index}"
        if not str(action.get("owner", "")).strip():
            return False, f"action_missing_owner:{index}"

    return True, "ok"