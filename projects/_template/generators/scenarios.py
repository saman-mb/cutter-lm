from __future__ import annotations

import random
from typing import Any


def sample_scenarios(count: int, seed: int, project: Any) -> list[dict[str, Any]]:
    """Return `count` synthetic scenario specs for the local teacher."""
    rng = random.Random(seed)
    system = "You are a deterministic JSON router. Return ONLY one valid JSON object."
    out: list[dict[str, Any]] = []
    for i in range(count):
        topic = rng.choice(["example_a", "example_b"])
        user_text = f"Sample user turn {i} for {topic}"
        out.append(
            {
                "id": f"{project.name}_{i:05d}",
                "category": topic,
                "user_text": user_text,
                "student_system": system,
                "student_user": user_text,
                "teacher_messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user_text},
                ],
            }
        )
    return out
