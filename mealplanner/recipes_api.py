"""TheMealDB client (free, no signup; uses the public test key '1').

Used for recipe INSPIRATION only. The final plan is composed and validated separately.
Everything returned here is treated as untrusted text.
"""
from __future__ import annotations

from mealplanner.guardrails import sanitize_untrusted
from mealplanner.http_client import guarded_get_json

BASE = "https://www.themealdb.com/api/json/v1/1"


def parse_meal(raw: dict) -> dict:
    """Normalise a raw TheMealDB meal object (strIngredient1..20 / strMeasure1..20)."""
    ingredients = []
    for i in range(1, 21):
        name = (raw.get(f"strIngredient{i}") or "").strip()
        measure = (raw.get(f"strMeasure{i}") or "").strip()
        if name:
            ingredients.append(f"{measure} {name}".strip())
    return {
        "id": raw.get("idMeal", ""),
        "name": sanitize_untrusted(raw.get("strMeal", ""), 120),
        "category": sanitize_untrusted(raw.get("strCategory", ""), 60),
        "area": sanitize_untrusted(raw.get("strArea", ""), 60),
        "ingredients": [sanitize_untrusted(x, 80) for x in ingredients],
        "instructions": sanitize_untrusted(raw.get("strInstructions", ""), 600),
    }


def search_by_name(query: str) -> list[dict]:
    data = guarded_get_json(f"{BASE}/search.php", {"s": query})
    return [parse_meal(m) for m in (data.get("meals") or [])]


def filter_by_ingredient(ingredient: str) -> list[dict]:
    """Returns light records (id + name); use lookup() for details."""
    data = guarded_get_json(f"{BASE}/filter.php", {"i": ingredient})
    return [{"id": m.get("idMeal", ""), "name": sanitize_untrusted(m.get("strMeal", ""), 120)} for m in (data.get("meals") or [])]


def filter_by_area(area: str) -> list[dict]:
    """Recipes of one cuisine, e.g. 'Indian' or 'Chinese'. Light records (id + name)."""
    data = guarded_get_json(f"{BASE}/filter.php", {"a": area})
    return [{"id": m.get("idMeal", ""), "name": sanitize_untrusted(m.get("strMeal", ""), 120)} for m in (data.get("meals") or [])]


def search_by_cuisine(area: str, limit: int = 4) -> list[dict]:
    """Full records for up to `limit` recipes of a cuisine."""
    area = area.strip().title()
    if not area:
        return []
    results = []
    for item in filter_by_area(area)[: limit + 2]:
        detail = lookup(item["id"])
        if detail:
            results.append(detail)
        if len(results) >= limit:
            break
    return results


def lookup(meal_id: str) -> dict | None:
    data = guarded_get_json(f"{BASE}/lookup.php", {"i": meal_id})
    meals = data.get("meals") or []
    return parse_meal(meals[0]) if meals else None


def search_recipes(query: str, limit: int = 4) -> list[dict]:
    """Search by dish name first; fall back to main ingredient. Returns up to `limit` full records."""
    query = query.strip()
    if not query:
        return []
    results = search_by_name(query)
    if not results:
        light = filter_by_ingredient(query.split()[0])
        for item in light[:limit]:
            detail = lookup(item["id"])
            if detail:
                results.append(detail)
    return results[:limit]
