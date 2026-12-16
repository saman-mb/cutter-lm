from __future__ import annotations

from typing import Any

from core.recipes import sample_recipe_scenarios

BUCKET_WEIGHTS: dict[str, int] = {
    "billing": 3,
    "technical": 3,
    "shipping": 2,
    "account": 2,
    "outage": 2,
    "spam": 1,
}

TEMPLATES: dict[str, tuple[str, ...]] = {
    "billing": (
        "I was charged twice for my March subscription, please refund one",
        "How do I downgrade from the pro plan to the basic plan?",
        "My invoice shows the wrong VAT address, can it be corrected?",
    ),
    "technical": (
        "The app crashes every time I open the settings screen",
        "API returns 500 errors since this morning on the export endpoint",
        "Login page shows an invalid password error but my password is correct",
    ),
    "shipping": (
        "My order says delivered but the package never arrived",
        "Can I change the delivery address after placing the order?",
        "How do I start a return for the damaged lamp I received?",
    ),
    "account": (
        "I cannot log in, my account seems to be locked after too many attempts",
        "Please merge my old and new email addresses on the account",
        "How do I delete my account and all of my data?",
    ),
    "outage": (
        "The entire dashboard is down for all of our users right now",
        "Data from last night's import disappeared, we need it back",
        "Payment processing is failing for everyone in our workspace",
    ),
    "spam": (
        "Congrats! You qualify for an extended warranty, click here to claim",
        "Grow your follower count 10x with our agency, limited time offer",
    ),
}


def sample_scenarios(
    count: int,
    seed: int,
    project: Any,
    *,
    categories: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Return `count` support-triage scenarios from the shared recipe builder."""
    return sample_recipe_scenarios(
        project,
        count=count,
        seed=seed,
        templates=TEMPLATES,
        weights=BUCKET_WEIGHTS,
        categories=categories,
    )