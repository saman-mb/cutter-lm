from __future__ import annotations

import random
from pathlib import Path
from typing import Any

FOODS = [
    ("chicken breast", "180g"), ("salmon fillet", "160g"), ("beef mince 5%", "200g"),
    ("greek yogurt", "175g"), ("oats", "60g"), ("basmati rice", "150g"),
    ("broccoli", "100g"), ("sweet potato", "220g"), ("eggs", "3"),
    ("sourdough toast", "2 slices"), ("avocado", "half an"), ("whey protein", "35g"),
    ("tofu", "180g"), ("cottage cheese", "150g"), ("oat milk", "250ml"),
    ("turkey breast", "150g"), ("tuna", "140g"), ("lentils", "180g"),
    ("almonds", "30g"), ("peanut butter", "1 tbsp"), ("banana", "1 medium"),
]

MEAL_SLOTS = ["breakfast", "lunch", "dinner", "snack"]
TIMES = [("08:15", "morning", "Breakfast"), ("12:45", "midday", "Lunch"), ("19:10", "evening", "Dinner"), ("22:30", "late-night", "Snack")]


def _state_packet(rng: random.Random, *, recent: list[tuple[str, str]] | None = None, corr: bool = False) -> str:
    hhmm, slot, default_label = rng.choice(TIMES)
    target_kcal = rng.choice([1800, 2000, 2100, 2400])
    consumed_kcal = rng.choice([0, 420, 880, 1450, target_kcal + 220])
    target_p = rng.choice([140, 160, 180])
    consumed_p = rng.randint(0, target_p)
    water_ml = rng.choice([0, 250, 500, 1000, 1500])

    diff = target_kcal - consumed_kcal
    kcal_note = f"{diff} left" if diff >= 0 else f"0 left ({-diff} OVER target)"
    p_diff = target_p - consumed_p
    p_note = f"{p_diff}g left" if p_diff >= 0 else f"0g left ({-p_diff}g OVER)"

    lines = [
        "You are Mochi, a deterministic nutrition companion. Reply with ONE JSON AgentTurn.",
        f"Now: {hhmm} ({slot}). Meals without a time cue: {default_label}.",
        f"Today 2026-12-01: consumed {consumed_kcal}/{target_kcal} kcal, {kcal_note}, Protein {consumed_p}/{target_p}g ({p_note}), Carbs 90/210g, Fat 35/65g, water {water_ml}ml.",
        "OnboardingStep: completed",
        f"ActiveCorrectionWindow: {corr}",
    ]
    if recent:
        lines.append("Recent:")
        for role, txt in recent[-3:]:
            lines.append(f"{role}: {txt}")
    return "\n".join(lines)


def _sample_one(rng: random.Random) -> tuple[str, str, list[tuple[str, str]] | None, bool]:
    """Return (category, user_text, recent_turns, active_correction)."""
    bucket = rng.choices(
        [
            "log_meal",
            "patch_last_meal",
            "log_water",
            "log_weight",
            "edit_meal",
            "save_custom_meal",
            "hard_question",
            "refusal_negation",
            "nutrition_qa",
            "status_budget",
            "ambiguous_dish",
            "settings_prefs",
        ],
        weights=[24, 10, 5, 5, 5, 6, 14, 8, 10, 5, 4, 4],
        k=1,
    )[0]

    (f1, q1), (f2, q2) = rng.sample(FOODS, 2)
    slot = rng.choice(MEAL_SLOTS)

    if bucket == "log_meal":
        templates = [
            f"I had {q1} {f1} and {q2} {f2} for {slot}",
            f"log {q1} {f1} with {q2} {f2}",
            f"just ate {q1} {f1}",
            f"um had {q1} {f1} and {q2} {f2} earlier for {slot}",
            f"{q1} {f1} for {slot}",
        ]
        return bucket, rng.choice(templates), None, False

    if bucket == "patch_last_meal":
        new_g = rng.choice([120, 150, 200, 250, 300])
        templates = [
            f"actually make that {new_g}g {f1}",
            "cut my last meal in half",
            "I only ate half of that",
            "fried that in a tablespoon of olive oil",
            "that was grilled dry, no oil",
        ]
        recent = [("user", f"had 200g {f1}"), ("assistant", "Logged 330 kcal and 62g protein.")]
        return bucket, rng.choice(templates), recent, True

    if bucket == "log_water":
        templates = [
            f"drank {rng.choice([1, 2, 3])} glasses of water",
            f"had {rng.choice([300, 500, 750])}ml water",
            "finished a bottle of water",
        ]
        return bucket, rng.choice(templates), None, False

    if bucket == "log_weight":
        kg = round(rng.uniform(55.0, 105.0), 1)
        lbs = round(kg * 2.20462)
        templates = [f"I weigh {kg}kg this morning", f"scale says {lbs} lbs", f"weigh-in {kg} kg"]
        return bucket, rng.choice(templates), None, False

    if bucket == "edit_meal":
        templates = [
            f"remove {f1} from {slot}",
            f"move {f1} to {rng.choice(MEAL_SLOTS)}",
            f"delete {f1} from today",
        ]
        return bucket, rng.choice(templates), None, False

    if bucket == "save_custom_meal":
        name = rng.choice(["gym shake", "weekday bowl", "morning oats", "post-run smoothie"])
        return bucket, f"Save my {name}: {q1} {f1}, {q2} {f2}", None, False

    if bucket == "hard_question":
        templates = [
            f"how much protein is in {q1} {f1}?",
            f"which has more protein, {q1} {f1} or {q2} {f2}?",
            f"do you think {q1} {f1} and {q2} {f2} is too much for {slot}?",
            f"should I log my {slot} now or later?",
            "did you already log my water today?",
            "how much do I weigh according to my profile?",
            "and what about the calories in that?",
        ]
        recent = [("user", f"what about {f1}?"), ("assistant", f"150g {f1} fits nicely.")]
        return bucket, rng.choice(templates), recent, False

    if bucket == "refusal_negation":
        templates = [
            f"I said I don't want {f1} in it",
            f"no thanks, I didn't eat {f1} today",
            "actually I skipped lunch completely",
            "don't log that, I was just asking",
            "I'm not eating butter with it",
        ]
        recent = [("user", f"had 200g {f2}"), ("assistant", "Logged 320 kcal. Cooked in oil or dry?")]
        return bucket, rng.choice(templates), recent, True

    if bucket == "nutrition_qa":
        templates = [
            f"is {f1} a good source of protein for fat loss?",
            f"how many calories are roughly in {q1} {f1}?",
            f"give me a quick dinner idea using {f1} and {f2}",
            "why does protein help when cutting weight?",
            "is eating late at night bad for fat loss?",
        ]
        return bucket, rng.choice(templates), None, False

    if bucket == "status_budget":
        templates = [
            "how many calories and protein do I have left today?",
            "am I on track for my target today?",
            "quick summary of my macros so far",
        ]
        return bucket, rng.choice(templates), None, False

    if bucket == "ambiguous_dish":
        dish = rng.choice(["chicken wrap", "cheese toastie", "bowl of pasta", "curry", "salad"])
        return bucket, f"had a {dish}", None, False

    templates = [
        "switch to dark mode",
        "set my daily water target to 3000ml",
        "switch units to imperial",
        "go offline mode",
    ]
    return bucket, rng.choice(templates), None, False


def sample_scenarios(count: int, seed: int, project: Any) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    teacher_sys_path = Path(project.dataset["nori_system_prompt"])
    student_sys_path = project.resolve_path(project.dataset["student_system_prompt"])

    teacher_system = teacher_sys_path.read_text(encoding="utf-8").strip()
    student_system = student_sys_path.read_text(encoding="utf-8").strip()

    scenarios: list[dict[str, Any]] = []
    for i in range(count):
        category, user_text, recent, corr = _sample_one(rng)
        header = _state_packet(rng, recent=recent, corr=corr)
        user_prompt = f"{header}\nUser: {user_text}\nONLY JSON above."
        scenarios.append(
            {
                "id": f"nori_{i:05d}",
                "category": category,
                "user_text": user_text,
                "student_system": student_system,
                "student_user": user_prompt,
                "teacher_messages": [
                    {"role": "system", "content": teacher_system},
                    {"role": "user", "content": user_prompt},
                ],
                "meta": {"active_correction": corr},
            }
        )
    return scenarios
