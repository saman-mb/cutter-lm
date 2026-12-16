from __future__ import annotations

from typing import Any

from core.recipes import sample_recipe_scenarios

BUCKET_WEIGHTS: dict[str, int] = {
    "grocery": 3,
    "restaurant": 3,
    "fuel": 2,
    "pharmacy": 2,
    "missing_total": 2,
}

TEMPLATES: dict[str, tuple[str, ...]] = {
    "grocery": (
        "GREENFIELD MARKET 12 Oct 2024 | 2x Oat milk 4.50 | Sourdough loaf 3.80 | TOTAL 8.30",
        "Corner Grocer 03/11/2024 | Bananas 1.20 eggs 3.40 | Card 4.60",
        "ValueMart #221 | Milk 2.99 bread 2.10 cheese 5.45 | Total EUR 10.54",
    ),
    "restaurant": (
        "Tavola Bistro | 2x Margherita 24.00 | House red 12.00 | Tip 4.00 | Total 40.00",
        "Noodle Bar receipt 2024-09-28 ramen 13.50 gyoza 6.00 total 19.50 GBP",
        "Casa Taco | tacos x3 15.00 horchata 4.50 | TOTAL $19.50",
    ),
    "fuel": (
        "Shell Station 44 | 32.4 L at 1.79 | Total 58.00 USD",
        "BP fuel 14 Oct | 11.2 gallons 3.49 | 39.09",
        "Esso mini market | diesel 40L 68.40 | car wash 5.00 | total 73.40",
    ),
    "pharmacy": (
        "HealthPlus Pharmacy | Ibuprofen 200mg 6.99 | Bandages 3.25 | Total 10.24",
        "City Drugs | vitamins 12.90 toothpaste 2.60 | EUR 15.50",
        "Rx Depot | prescription copay 15.00 | total 15.00 USD",
    ),
    "missing_total": (
        "CORNER SHOP | items scanned: tea 2.50 sugar 1.90 | TOTAL illegible smudge",
        "FreshCo till 7 | receipt torn before the total line",
        "Market 88 | basket of vegetables | total line cut off",
    ),
}


def sample_scenarios(
    count: int,
    seed: int,
    project: Any,
    *,
    categories: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Return `count` receipt-parsing scenarios from the shared recipe builder."""
    return sample_recipe_scenarios(
        project,
        count=count,
        seed=seed,
        templates=TEMPLATES,
        weights=BUCKET_WEIGHTS,
        categories=categories,
    )