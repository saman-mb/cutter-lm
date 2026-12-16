from __future__ import annotations

from typing import Any

VALID_QUEUES = {"billing", "account", "technical", "shipping", "sales", "spam"}
VALID_PRIORITIES = {"low", "normal", "high", "urgent"}


def check_sample(record: dict[str, Any], parsed: dict[str, Any]) -> tuple[bool, str]:
    """Enforce the support-triage contract: queue, priority policy, summary."""
    queue = parsed.get("queue")
    if queue not in VALID_QUEUES:
        return False, f"invalid_queue:{queue}"

    priority = parsed.get("priority")
    if priority not in VALID_PRIORITIES:
        return False, f"invalid_priority:{priority}"

    summary = str(parsed.get("summary", "")).strip()
    if len(summary) < 3:
        return False, "summary_too_short"

    if queue == "spam" and (priority != "low" or parsed.get("needs_human") is not False):
        return False, f"spam_policy_violation:{priority}:{parsed.get('needs_human')}"

    if queue != "spam" and priority == "urgent" and parsed.get("needs_human") is not True:
        return False, "urgent_requires_human"

    category = str(record.get("category", ""))
    if category == "outage" and priority != "urgent":
        return False, f"outage_not_urgent:{priority}"

    return True, "ok"