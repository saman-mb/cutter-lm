from __future__ import annotations

from typing import Any

VALID_LABELS = {"spam", "newsletter", "invoice", "urgent", "personal", "other"}
VALID_PRIORITIES = {"low", "normal", "high"}


def check_sample(record: dict[str, Any], parsed: dict[str, Any]) -> tuple[bool, str]:
    """Enforce the email triage contract: labels, priorities, and reply policy."""
    label = parsed.get("label")
    if label not in VALID_LABELS:
        return False, f"invalid_label:{label}"

    priority = parsed.get("priority")
    if priority not in VALID_PRIORITIES:
        return False, f"invalid_priority:{priority}"

    if label == "spam" and parsed.get("reply_needed") is not False:
        return False, "spam_must_not_request_reply"
    if label == "urgent" and priority != "high":
        return False, f"urgent_requires_high_priority:{priority}"
    if label == "urgent" and parsed.get("reply_needed") is not True:
        return False, "urgent_requires_reply"

    if label == "invoice" and priority not in {"high", "normal"}:
        return False, f"invoice_low_priority:{priority}"

    if str(record.get("category", "")) == "spam" and label not in {"spam", "other"}:
        return False, f"spam_category_mislabeled:{label}"

    return True, "ok"