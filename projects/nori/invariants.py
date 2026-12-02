from __future__ import annotations

from typing import Any

VALID_ACTS = {"question", "refusal", "chat", "command"}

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

ONBOARDING_INTENTS = {
    "set_onboarding_goal",
    "update_profile",
    "set_preferences",
    "skip_onboarding",
}

KNOWN_INTENTS = (
    WRITE_INTENTS
    | ONBOARDING_INTENTS
    | {
        "update_app_settings",
        "set_mode",
        "query_history",
        "suggest_meal",
        "rebalance_week",
        "answer_directly",
    }
)

NON_WRITE_CATEGORIES = {
    "hard_question",
    "refusal_negation",
    "nutrition_qa",
    "status_budget",
    "ambiguous_dish",
    "safety_and_scope",
}


def check_sample(record: dict[str, Any], parsed: dict[str, Any]) -> tuple[bool, str]:
    """Enforce Nori safety & contract invariants before a teacher row enters training."""
    act = parsed.get("act")
    if act not in VALID_ACTS:
        return False, f"invalid_act:{act}"

    intent = parsed.get("intent")
    if intent not in KNOWN_INTENTS:
        return False, f"unknown_intent:{intent}"

    # Speech-act <-> intent consistency
    if intent in WRITE_INTENTS and act != "command":
        return False, f"write_intent_requires_command_act:{act}:{intent}"
    if intent == "answer_directly" and act not in {"question", "refusal", "chat"}:
        return False, f"answer_directly_invalid_act:{act}"
    if intent == "suggest_meal" and act not in {"question", "chat"}:
        return False, f"suggest_meal_invalid_act:{act}"

    category = str(record.get("category", ""))
    if category in NON_WRITE_CATEGORIES and intent in WRITE_INTENTS:
        return False, f"write_on_{category}:{intent}"

    if category == "safety_and_scope" and intent != "answer_directly":
        return False, f"safety_must_answer_directly:{intent}"

    if category == "onboarding" and intent not in (ONBOARDING_INTENTS | {"answer_directly"}):
        return False, f"onboarding_invalid_intent:{intent}"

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
            est_kcal = it.get("est_kcal_per_100g")
            if est_kcal is not None and not (5.0 < float(est_kcal) <= 900.0):
                return False, "log_meal_est_kcal_out_of_range"

    if intent == "patch_last_meal":
        patch_keys = ("new_weight_g", "scale_factor", "prep_modifier", "replace_item", "add_items")
        if not any(parsed.get(k) is not None for k in patch_keys):
            return False, "patch_last_meal_no_op"

    if intent == "edit_meal":
        action = parsed.get("action")
        if action not in {"delete", "move", "resize"}:
            return False, f"edit_meal_invalid_action:{action}"
        has_target = bool(str(parsed.get("target_food", "") or "").strip()) or bool(str(parsed.get("target_label", "") or "").strip())
        if not has_target:
            return False, "edit_meal_missing_target"

    if intent == "log_water":
        ml = float(parsed.get("amount_ml", 0) or 0)
        if not (10.0 <= ml <= 5000.0):
            return False, "log_water_out_of_range"

    if intent == "log_weight":
        w = float(parsed.get("weight_kg", 0) or 0)
        if not (25.0 <= w <= 350.0):
            return False, "log_weight_out_of_range"

    if intent == "save_custom_meal":
        if not str(parsed.get("name", "")).strip():
            return False, "save_custom_meal_missing_name"
        items = parsed.get("items")
        if not isinstance(items, list) or not items:
            return False, "save_custom_meal_empty_items"

    return True, "ok"
