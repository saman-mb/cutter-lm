from __future__ import annotations

from typing import Any

from core.recipes import sample_recipe_scenarios

BUCKET_WEIGHTS: dict[str, int] = {
    "actions": 3,
    "no_actions": 1,
}

TEMPLATES: dict[str, tuple[str, ...]] = {
    "actions": (
        "Sprint review: Jo fixes the retry bug by 2025-03-21 and Pieter drafts the changelog. Decided to cut the beta scope.",
        "Hiring sync: Ana books the panel for Thursday, Wei sends the take-home refresh to candidates.",
        "Launch prep: Sam verifies the pricing page copy, Rina schedules the support briefing for Friday.",
        "Data guild: Omar exports the churn cohort, Bea writes the summary for the all-hands.",
    ),
    "no_actions": (
        "Knowledge share: three talks on caching, tracing, and feature flags. No follow-ups were promised.",
        "All-hands: leadership recapped the quarter and took audience questions. Nothing was assigned.",
        "Community call: we compared roadmap notes with the user group and agreed to reconvene next season.",
        "Demo day: teams showed in-flight work; feedback was positive and no tasks were created.",
    ),
}


def sample_scenarios(
    count: int,
    seed: int,
    project: Any,
    *,
    categories: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Return `count` meeting-notes scenarios from the shared recipe builder."""
    return sample_recipe_scenarios(
        project,
        count=count,
        seed=seed,
        templates=TEMPLATES,
        weights=BUCKET_WEIGHTS,
        categories=categories,
    )