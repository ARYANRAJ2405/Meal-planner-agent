"""Pydantic models. MealPlan is what Gemini must return (structured output).

Design note: recipes are defined once and referenced by id from each day. That keeps the
model's output short (a week of 14 meals would otherwise repeat full recipes) and makes the
grocery list a simple count-and-sum. No field has a default value, because some structured
output back-ends reject schemas with defaults.
"""
from __future__ import annotations

from pydantic import BaseModel, Field


class Ingredient(BaseModel):
    name: str = Field(description="Ingredient name, singular, e.g. 'chicken breast'")
    quantity: float = Field(description="Amount for ONE serving, greater than 0")
    unit: str = Field(description="One of: g, ml, tsp, tbsp, cup, pcs")


class Recipe(BaseModel):
    id: str = Field(description="Short unique id such as 'r1', 'r2'")
    name: str
    slot: str = Field(description="Which meal this recipe is for: exactly the label given in the instructions")
    calories: int = Field(description="kcal per serving (recomputed from macros by the app)")
    protein_g: float
    carbs_g: float
    fat_g: float
    prep_minutes: int
    ingredients: list[Ingredient]
    steps: list[str] = Field(description="5 to 8 detailed cooking steps with heat, timing, and doneness cues")


class DayPlan(BaseModel):
    day: str = Field(description="'Day 1', 'Day 2', ...")
    meal_1: str = Field(description="Recipe id for the first meal of the day")
    meal_2: str = Field(description="Recipe id for the second meal of the day")


class MealPlan(BaseModel):
    recipes: list[Recipe]
    days: list[DayPlan]
    notes: str = Field(description="One or two sentences on how the plan fits the goal and preferences")
