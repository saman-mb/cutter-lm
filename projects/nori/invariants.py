from __future__ import annotations

from typing import Any

WRITE_INTENTS = {
    "log_meal",
    "patch_last_meal",
    "undo_last_meal",
    "log_water",
    "log_weight",
    "edit_meal",
    "save_custom_meal",
    "compose_meal",
}

KNOWN_INTENTS = WRITE_INTENTS | {
    "set_onboarding_goal",
    "update_profile",
    "set_preferences",
    "update_app_settings",
    "set_mode",
    "skip_onboarding",
    "query_history",
    "suggest_meal",
    "rebalance_week",
    "answer_directly",
}


def check_sample(record: dict[str, Any], parsed: dict[str, Any]) -> tuple[bool, str]:
    """Enforce Nori safety & contract invariants before a teacher row enters training."""
    intent = parsed.get("intent")
    if intent not in KNOWN_INTENTS:
        return False, f"unknown_intent:{intent}"

    category = str(record.get("category", ""))
    if (
        category in {"hard_question", "refusal_negation", "nutrition_qa", "status_budget", "ambiguous_dish"}
        and intent in WRITE_INTENTS
    ):
        return False, f"write_on_{category}:{intent}"

    if intent == "answer_directly":
        reply = str(parsed.get("reply", "")).strip()
        if len(reply) < 4:
            return False, "empty_answer_directly_reply"
        if len(reply.split()) > 45:
            return False, "reply_too_long"

    if intent == "log_meal":
        items = parsed.get("items")
        if not isinstance(items, list) or not items:
            return False, "log_meal_empty_items"
        for it in items:
            if not isinstance(it, dict) or not str(it.get("item", "")).strip():
                return False, "log_meal_missing_item_name"
            if float(it.get("weight_g", 0) or 0) <= 0:
                return False, "log_meal_nonpositive_weight"

    if intent == "log_weight":
        w = float(parsed.get("weight_kg", 0) or 0)
        if not (25.0 <= w <= 350.0):
            return False, "log_weight_out_of_range"

    return True, "ok"
