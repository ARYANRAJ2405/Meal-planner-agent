"""Deterministic helpers for working with a MealPlan."""
from __future__ import annotations

from mealplanner import config
from mealplanner.schemas import DayPlan, MealPlan, Recipe

SLOT_ATTRS = tuple(zip(config.MEAL_LABELS, ("meal_1", "meal_2")))  # (label, DayPlan attribute)


def recipes_by_id(plan: MealPlan) -> dict[str, Recipe]:
    return {r.id.strip(): r for r in plan.recipes}


def day_recipe_ids(day: DayPlan) -> list[str]:
    return [getattr(day, attr).strip() for _, attr in SLOT_ATTRS]


def normalize_plan(plan: MealPlan) -> MealPlan:
    """Fix what code can fix, so the model is not asked to do arithmetic.

    * kcal per recipe is recomputed from macros (4 kcal/g protein and carbs, 9 kcal/g fat),
      which removes the usual inconsistency between a model's stated kcal and its macros.
    * ids are stripped; recipes that no day references are dropped (so they cannot trigger
      false validation failures).
    """
    plan = plan.model_copy(deep=True)
    for recipe in plan.recipes:
        recipe.id = recipe.id.strip()
        recipe.protein_g = max(recipe.protein_g, 0.0)
        recipe.carbs_g = max(recipe.carbs_g, 0.0)
        recipe.fat_g = max(recipe.fat_g, 0.0)
        recipe.calories = round(4 * (recipe.protein_g + recipe.carbs_g) + 9 * recipe.fat_g)
    for day in plan.days:
        for _, attr in SLOT_ATTRS:
            setattr(day, attr, getattr(day, attr).strip())
    used = {rid for day in plan.days for rid in day_recipe_ids(day)}
    plan.recipes = [r for r in plan.recipes if r.id in used]
    return plan


def day_totals(plan: MealPlan) -> list[dict]:
    """Per-day totals computed from the recipes the day references."""
    lookup = recipes_by_id(plan)
    rows = []
    for day in plan.days:
        recipes = [lookup[rid] for rid in day_recipe_ids(day) if rid in lookup]
        rows.append(
            {
                "day": day.day,
                "calories": round(sum(r.calories for r in recipes)),
                "protein_g": round(sum(r.protein_g for r in recipes)),
                "carbs_g": round(sum(r.carbs_g for r in recipes)),
                "fat_g": round(sum(r.fat_g for r in recipes)),
            }
        )
    return rows


def plan_rows(plan: MealPlan) -> list[dict]:
    """Rows for the weekly table: one per day with meal names and totals."""
    lookup = recipes_by_id(plan)
    totals = {t["day"]: t for t in day_totals(plan)}
    rows = []
    for day in plan.days:
        row = {"Day": day.day}
        for label, attr in SLOT_ATTRS:
            recipe = lookup.get(getattr(day, attr).strip())
            row[label] = f"{recipe.name} ({recipe.calories} kcal)" if recipe else "(missing)"
        total = totals[day.day]
        row["Total kcal"] = total["calories"]
        row["Protein (g)"] = total["protein_g"]
        row["Carbs (g)"] = total["carbs_g"]
        row["Fat (g)"] = total["fat_g"]
        rows.append(row)
    return rows


def recipe_usage(plan: MealPlan) -> dict[str, list[str]]:
    """recipe id -> list of day labels where it is eaten."""
    usage: dict[str, list[str]] = {}
    for day in plan.days:
        for rid in day_recipe_ids(day):
            usage.setdefault(rid, []).append(day.day)
    return usage
