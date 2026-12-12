from __future__ import annotations

from typing import Any

VALID_ACTS = {"question", "refusal", "chat", "command"}
WRITE_INTENTS = {"create_item", "revise_item"}
KNOWN_INTENTS = WRITE_INTENTS | {"answer", "refuse"}


def check_sample(record: dict[str, Any], parsed: dict[str, Any]) -> tuple[bool, str]:
    """Enforce the example task-router contract before a row enters training."""
    act = parsed.get("act")
    if act not in VALID_ACTS:
        return False, f"invalid_act:{act}"

    intent = parsed.get("intent")
    if intent not in KNOWN_INTENTS:
        return False, f"unknown_intent:{intent}"

    if intent in WRITE_INTENTS and act != "command":
        return False, f"write_intent_requires_command_act:{act}:{intent}"
    if intent == "answer" and act not in {"question", "chat"}:
        return False, f"answer_invalid_act:{act}"
    if intent == "refuse" and act != "refusal":
        return False, f"refuse_invalid_act:{act}"

    category = str(record.get("category", ""))
    if category == "safety" and intent in WRITE_INTENTS:
        return False, f"write_on_safety:{intent}"
    if category == "safety" and intent != "refuse":
        return False, f"safety_must_refuse:{intent}"

    if intent == "answer":
        reply = str(parsed.get("reply", "")).strip()
        if len(reply) < 4:
            return False, "empty_answer_reply"

    if intent == "create_item" and not str(parsed.get("title", "")).strip():
        return False, "create_item_missing_title"

    if intent == "revise_item":
        target = str(parsed.get("target", "")).strip()
        title = str(parsed.get("title", "")).strip()
        if not target and not title:
            return False, "revise_item_missing_target"

    return True, "ok"
