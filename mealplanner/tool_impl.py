"""Tool logic as plain functions (no LangChain import), so it can be unit-tested offline.

`tools.py` wraps these with LangChain's @tool decorator. Every function returns a string the
model can read, never raises, and never returns raw external text without sanitising it.
"""
from __future__ import annotations

import json

from mealplanner import config, recipes_api
from mealplanner.guardrails import wrap_untrusted
from mealplanner.validator import find_allergen_hits, find_excluded_hits


def search_recipes_impl(query: str, allergens: list[str] | None = None) -> str:
    try:
        results = recipes_api.search_recipes(query)
    except Exception as exc:  # network, JSON, blocked host...
        return f"Tool error: the recipe service is unavailable ({type(exc).__name__}). Continue without it."
    if not results:
        return "No recipes found. Try a simpler dish name or a single main ingredient."

    return _filter_recipes(results, allergens)


def _filter_recipes(results: list[dict], allergens: list[str] | None = None) -> str:
    allergens = config.ALLERGENS if allergens is None else allergens
    safe, dropped = [], 0
    for meal in results:
        text = " | ".join([meal["name"], *meal["ingredients"]])
        if find_allergen_hits(text, allergens) or find_excluded_hits(text, config.EXCLUDED_FOODS):
            dropped += 1
            continue
        safe.append(
            {
                "name": meal["name"],
                "category": meal["category"],
                "area": meal["area"],
                "ingredients": meal["ingredients"],
                "method_excerpt": meal["instructions"][:300],
            }
        )
    return wrap_untrusted("themealdb", json.dumps({"recipes": safe, "removed_for_allergens_or_exclusions": dropped}, ensure_ascii=False))


def search_by_cuisine_impl(cuisine: str, allergens: list[str] | None = None) -> str:
    try:
        results = recipes_api.search_by_cuisine(cuisine)
    except Exception as exc:
        return f"Tool error: the recipe service is unavailable ({type(exc).__name__}). Use your own knowledge of {cuisine} dishes."
    if not results:
        return (
            f"No '{cuisine}' recipes found. Valid cuisines include Indian, Chinese, Thai, Japanese, "
            "Italian, Mexican, Greek, Turkish, Vietnamese, Malaysian, French, British, American."
        )
    return _filter_recipes(results, allergens)


def check_allergens_impl(ingredients: list[str], allergens: list[str] | None = None) -> str:
    allergens = config.ALLERGENS if allergens is None else allergens
    text = " | ".join(str(i) for i in ingredients)
    problems = find_allergen_hits(text, allergens) + [
        f"excluded: {hit}" for hit in find_excluded_hits(text, config.EXCLUDED_FOODS)
    ]
    return json.dumps({"safe": not problems, "problems": problems})
