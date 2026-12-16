from __future__ import annotations

from typing import Any

from core.recipes import sample_recipe_scenarios

BUCKET_WEIGHTS: dict[str, int] = {
    "spam": 3,
    "newsletter": 2,
    "invoice": 3,
    "urgent": 3,
    "personal": 2,
    "other": 2,
}

TEMPLATES: dict[str, tuple[str, ...]] = {
    "spam": (
        "Your account will be suspended in 24 hours, verify your password now at bit.ly/secure-login",
        "Congratulations you won a free cruise, claim prize by calling 0900-NOW",
        "Nigerian prince needs help transferring 4 million dollars, keep 20 percent",
    ),
    "newsletter": (
        "This week in Rust: monthly digest of release notes and RFCs",
        "Your monthly gardening tips newsletter is here",
        "October recap of the OpenSource Foundation blog",
    ),
    "invoice": (
        "Invoice 2024-118 for cloud hosting is due on Friday",
        "Reminder: quarterly software license payment of 480 dollars is overdue",
        "Electric bill for March is attached, pay by the 15th to avoid fees",
    ),
    "urgent": (
        "Production database is down, outage page for the on-call engineer",
        "Client contract must be signed by 5pm today or the deal lapses",
        "Security incident: reset all API keys immediately",
    ),
    "personal": (
        "Dinner on Saturday at seven? Bring nothing but yourself",
        "Happy birthday! Hope this year treats you well",
        "Can you cover my shift on Thursday? I have a doctor appointment",
    ),
    "other": (
        "Question about the return policy on order 5521",
        "Following up on the conference talk proposal",
        "Do you have the link to the shared doc from Tuesday",
    ),
}


def sample_scenarios(
    count: int,
    seed: int,
    project: Any,
    *,
    categories: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Return `count` email-triage scenarios from the shared recipe builder."""
    return sample_recipe_scenarios(
        project,
        count=count,
        seed=seed,
        templates=TEMPLATES,
        weights=BUCKET_WEIGHTS,
        categories=categories,
    )