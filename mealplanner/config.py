"""Central configuration.

EDIT THE TWO LISTS BELOW. They are enforced in code by `validator.py` after the model
has produced a plan. The LLM is told about them, but it is never trusted to honour them:
a plan that contains any of these is rejected and regenerated, and never shown.
"""
from __future__ import annotations

import os
from pathlib import Path

# --------------------------------------------------------------------------------------
# EDIT ME: your allergens. Known keys (see validator.ALLERGEN_TERMS):
#   peanut, tree_nut, shellfish, fish, dairy, egg, gluten, soy, sesame
# Anything else you type is matched literally (e.g. "kiwi", "celery").
# The two values below are PLACEHOLDERS, replace them with your real allergens.
# --------------------------------------------------------------------------------------
ALLERGENS: list[str] = ["red meat", "banana","chickpeas","fenugreek","guava"]

# Other foods you never want in a plan (dislikes, not allergies). Matched literally.
EXCLUDED_FOODS: list[str] = []

# --------------------------------------------------------------------------------------
# Plan behaviour
# --------------------------------------------------------------------------------------
DEFAULT_PLAN_DAYS = 7
MIN_PLAN_DAYS = 2
MAX_PLAN_DAYS = 7
# Two meals per day. Change the labels if you eat at other times, e.g. ("Breakfast", "Dinner").
MEAL_LABELS = ("Lunch", "Dinner")

CALORIE_TOLERANCE = 0.10  # each day's total must be within +/-10% of the target (soft check)
PROTEIN_MIN_RATIO = 0.70  # suggested meals may provide 70% of the calculated protein target
MAX_COMPOSE_ATTEMPTS = 3  # compose -> validate -> retry loop
AGENT_RECURSION_LIMIT = 25  # hard cap on the research agent's steps
MODEL_TEMPERATURE = 0.85  # more variety between runs while retaining usable structure

MAX_COMMENT_CHARS = 500
MAX_FEEDBACK_CHARS = 500
MAX_PROTEIN_RATIO = 1.00  # suggested meals must not exceed the calculated protein target

# Only these hosts may be called by the tools (defence against SSRF / tool misuse).
ALLOWED_API_HOSTS = frozenset({"www.themealdb.com"})

CACHE_DIR = Path(os.environ.get("MEALPLANNER_CACHE_DIR", ".cache"))
CACHE_TTL_SECONDS = 7 * 24 * 3600


def gemini_model() -> str:
    """Model id. Override with GEMINI_MODEL if your key does not have access to this one."""
    return os.environ.get("GEMINI_MODEL", "gemini-3.5-flash")

