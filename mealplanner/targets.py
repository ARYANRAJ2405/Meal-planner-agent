"""Calorie and macro targets. Pure, deterministic maths: the LLM never computes these.

BMR uses the Mifflin-St Jeor equation, which needs age and sex in addition to weight and
height. TDEE = BMR x an activity factor chosen from gym days per week.
These are estimates for healthy adults, not medical advice.
"""
from __future__ import annotations

from dataclasses import dataclass, field

GOALS: dict[str, dict[str, float]] = {
    # Moderate protein targets; the planner is intended to be balanced rather than protein-heavy.
    "Slight weight loss": {"calorie_adjust": -0.10, "protein_g_per_kg": 1.2},
    "Lose fat": {"calorie_adjust": -0.20, "protein_g_per_kg": 1.4},
    "Maintain weight": {"calorie_adjust": 0.00, "protein_g_per_kg": 1.2},
    "Build muscle": {"calorie_adjust": 0.10, "protein_g_per_kg": 1.4},
}

# Conservative safety floors so a "lose fat" request can never produce a crash diet.
CALORIE_FLOOR = {"Male": 1500, "Female": 1200}

FAT_SHARE_OF_CALORIES = 0.25
MAX_PROTEIN_SHARE_OF_CALORIES = 0.40


@dataclass
class Targets:
    bmr: int
    tdee: int
    calories: int
    protein_g: int
    carbs_g: int
    fat_g: int
    goal: str
    activity_factor: float
    notes: list[str] = field(default_factory=list)


def activity_factor(gym_days: int) -> float:
    """Map gym days per week to a standard activity multiplier."""
    if gym_days <= 0:
        return 1.2
    if gym_days <= 2:
        return 1.375
    if gym_days <= 5:
        return 1.55  # 3-5 sessions a week
    return 1.725


def bmr_mifflin_st_jeor(weight_kg: float, height_cm: float, age: int, sex: str) -> float:
    base = 10 * weight_kg + 6.25 * height_cm - 5 * age
    return base + 5 if sex == "Male" else base - 161


def compute_targets(
    weight_kg: float,
    height_cm: float,
    age: int,
    sex: str,
    goal: str,
    gym_days: int = 4,
) -> Targets:
    """Return daily calorie and macro targets. Raises ValueError on invalid input."""
    if sex not in CALORIE_FLOOR:
        raise ValueError("Sex must be 'Male' or 'Female' (needed for the BMR equation).")
    if goal not in GOALS:
        raise ValueError(f"Goal must be one of: {', '.join(GOALS)}.")
    if not 30 <= weight_kg <= 300:
        raise ValueError("Weight must be between 30 and 300 kg.")
    if not 120 <= height_cm <= 230:
        raise ValueError("Height must be between 120 and 230 cm.")
    if not 18 <= age <= 80:
        raise ValueError("This planner is for adults aged 18 to 80.")
    if not 0 <= gym_days <= 7:
        raise ValueError("Gym days per week must be between 0 and 7.")

    notes: list[str] = []
    bmr = bmr_mifflin_st_jeor(weight_kg, height_cm, age, sex)
    factor = activity_factor(gym_days)
    tdee = bmr * factor

    goal_cfg = GOALS[goal]
    calories = tdee * (1 + goal_cfg["calorie_adjust"])

    floor = CALORIE_FLOOR[sex]
    if calories < floor:
        calories = floor
        notes.append(f"Calories were raised to a safety floor of {floor} kcal/day.")

    protein_g = goal_cfg["protein_g_per_kg"] * weight_kg
    protein_cap = MAX_PROTEIN_SHARE_OF_CALORIES * calories / 4
    if protein_g > protein_cap:
        protein_g = protein_cap
        notes.append("Protein was capped at 40% of calories.")

    fat_g = FAT_SHARE_OF_CALORIES * calories / 9
    carbs_g = max((calories - 4 * protein_g - 9 * fat_g) / 4, 0)

    return Targets(
        bmr=round(bmr),
        tdee=round(tdee),
        calories=round(calories),
        protein_g=round(protein_g),
        carbs_g=round(carbs_g),
        fat_g=round(fat_g),
        goal=goal,
        activity_factor=factor,
        notes=notes,
    )
