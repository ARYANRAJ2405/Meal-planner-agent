"""Deterministic plan validation. This is the safety gate: nothing reaches the user unless
the HARD checks pass, whatever the LLM claims.

HARD violations (plan is never shown): allergens, excluded foods, dangling recipe ids.
SOFT violations (plan is shown with a warning after retries): calories/protein off target,
wrong number of days, odd units or missing steps.

Allergen matching is best-effort keyword matching with word boundaries and a few safe
phrases (e.g. "coconut milk" is not dairy). It is conservative on purpose: it prefers a false
alarm to a miss. It is not a substitute for reading labels if you have a serious allergy.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache

from mealplanner import config
from mealplanner.plan_utils import SLOT_ATTRS, day_recipe_ids, day_totals, recipes_by_id
from mealplanner.schemas import MealPlan, Recipe
from mealplanner.targets import Targets

ALLERGEN_TERMS: dict[str, list[str]] = {
    "peanut": ["peanut", "groundnut", "arachis", "satay"],
    "tree_nut": [
        "almond", "cashew", "walnut", "pecan", "pistachio", "hazelnut", "macadamia",
        "brazil nut", "pine nut", "praline", "marzipan", "frangipane", "nutella",
    ],
    "shellfish": [
        "shrimp", "prawn", "crab", "lobster", "crayfish", "crawfish", "scampi", "langoustine",
        "krill", "clam", "mussel", "oyster", "scallop", "abalone", "squid", "calamari",
        "octopus", "cuttlefish",
    ],
    "fish": [
        "fish", "salmon", "tuna", "cod", "haddock", "tilapia", "trout", "sardine", "anchovy",
        "anchovies", "mackerel", "herring", "halibut", "snapper", "pollock", "catfish",
        "worcestershire",
    ],
    "dairy": [
        "milk", "cheese", "butter", "yogurt", "yoghurt", "cream", "ghee", "paneer", "whey",
        "casein", "buttermilk", "curd", "custard", "ice cream", "mozzarella", "parmesan",
        "cheddar", "feta", "ricotta", "mascarpone", "kefir", "milkshake",
    ],
    "egg": ["egg", "mayonnaise", "mayo", "meringue", "aioli", "albumin", "omelette", "omelet", "frittata", "quiche"],
    "gluten": [
        "wheat", "barley", "rye", "spelt", "semolina", "couscous", "bulgur", "seitan", "farro",
        "bread", "breadcrumb", "pasta", "spaghetti", "macaroni", "noodle", "flour", "soy sauce", "beer",
    ],
    "soy": ["soy", "soya", "tofu", "tempeh", "edamame", "miso", "tamari", "shoyu", "natto"],
    "sesame": ["sesame", "tahini", "gomashio"],
}

ALLERGEN_ALIASES = {
    "peanuts": "peanut", "groundnut": "peanut",
    "nuts": "tree_nut", "tree nut": "tree_nut", "tree nuts": "tree_nut", "treenut": "tree_nut", "nut": "tree_nut",
    "shellfish": "shellfish", "seafood": "shellfish", "prawn": "shellfish", "shrimp": "shellfish",
    "milk": "dairy", "lactose": "dairy",
    "eggs": "egg",
    "wheat": "gluten",
    "soya": "soy",
}

# Phrases that contain an allergen word but are NOT that allergen. Applied per allergen only,
# so removing "almond milk" while scanning for dairy does not hide it from the tree_nut scan.
SAFE_PHRASES: dict[str, list[str]] = {
    "dairy": [
        "coconut milk", "coconut cream", "coconut yogurt", "coconut yoghurt", "coconut butter",
        "cocoa butter", "shea butter", "cream of tartar", "butter bean", "oat milk", "rice milk",
        "soy milk", "soya milk", "almond milk", "cashew milk", "peanut butter", "almond butter",
        "nut butter", "sunflower seed butter", "apple butter",
    ],
    "gluten": [
        "rice flour", "almond flour", "coconut flour", "chickpea flour", "gram flour", "corn flour",
        "cornflour", "buckwheat flour", "rice noodle", "rice pasta", "glass noodle",
    ],
}

_FREE_PHRASE = re.compile(r"\b[a-z]+[- ]free\b")  # "gluten-free", "dairy free", "peanut-free"

ALLOWED_UNITS = {"g", "ml", "tsp", "tbsp", "cup", "pcs"}


def canonical_allergen(name: str) -> str:
    key = name.strip().lower().replace("-", "_")
    spaced = key.replace("_", " ")
    if key in ALLERGEN_TERMS:
        return key
    if spaced in ALLERGEN_ALIASES:
        return ALLERGEN_ALIASES[spaced]
    if key in ALLERGEN_ALIASES:
        return ALLERGEN_ALIASES[key]
    return spaced  # custom allergen: matched literally


def _terms_for(allergen: str) -> list[str]:
    canonical = canonical_allergen(allergen)
    return ALLERGEN_TERMS.get(canonical, [canonical])


@lru_cache(maxsize=512)
def _pattern(term: str) -> re.Pattern[str]:
    return re.compile(rf"(?<![a-z]){re.escape(term)}(?:s|es)?(?![a-z])")


def _clean(text: str, canonical: str) -> str:
    text = text.lower()
    text = _FREE_PHRASE.sub(" ", text)
    for phrase in SAFE_PHRASES.get(canonical, []):
        text = text.replace(phrase, " ")
    return text


def find_allergen_hits(text: str, allergens: list[str]) -> list[str]:
    """Return human-readable hits like "peanut (matched 'peanut butter')". Empty if safe."""
    hits: list[str] = []
    for allergen in allergens:
        canonical = canonical_allergen(allergen)
        cleaned = _clean(text, canonical)
        for term in _terms_for(allergen):
            match = _pattern(term).search(cleaned)
            if match:
                hits.append(f"{allergen} (matched '{match.group(0)}')")
                break
    return hits


def find_excluded_hits(text: str, excluded: list[str]) -> list[str]:
    lowered = text.lower()
    hits = []
    for food in excluded:
        term = food.strip().lower()
        if term and _pattern(term).search(lowered):
            hits.append(f"{food} (matched '{term}')")
    return hits


@dataclass
class ValidationResult:
    hard: list[str] = field(default_factory=list)
    soft: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """True when no HARD violation exists: the plan may be shown (soft ones as warnings)."""
        return not self.hard

    @property
    def clean(self) -> bool:
        return not self.hard and not self.soft

    @property
    def all(self) -> list[str]:
        return self.hard + self.soft


def _recipe_text(recipe: Recipe) -> str:
    parts = [recipe.name, *[i.name for i in recipe.ingredients], *recipe.steps]
    return " | ".join(parts)


def validate_plan(
    plan: MealPlan,
    targets: Targets,
    expected_days: int,
    allergens: list[str] | None = None,
    excluded: list[str] | None = None,
) -> ValidationResult:
    """Validate a NORMALISED plan (see plan_utils.normalize_plan)."""
    allergens = config.ALLERGENS if allergens is None else allergens
    excluded = config.EXCLUDED_FOODS if excluded is None else excluded
    result = ValidationResult()
    lookup = recipes_by_id(plan)

    # --- HARD: every recipe is scanned for allergens and excluded foods ------------------
    for recipe in plan.recipes:
        text = _recipe_text(recipe)
        for hit in find_allergen_hits(text, allergens):
            result.hard.append(f"Recipe '{recipe.name}' contains allergen {hit}.")
        for hit in find_excluded_hits(text, excluded):
            result.hard.append(f"Recipe '{recipe.name}' contains excluded food {hit}.")

    # --- HARD: every day must reference existing recipes ---------------------------------
    for day in plan.days:
        for rid in day_recipe_ids(day):
            if rid not in lookup:
                result.hard.append(f"{day.day} references unknown recipe id '{rid}'.")

    # --- SOFT: structure and nutrition ---------------------------------------------------
    if len(plan.days) != expected_days:
        result.soft.append(f"Plan has {len(plan.days)} days but {expected_days} were requested.")

    for day in plan.days:
        for slot, attr in SLOT_ATTRS:
            recipe = lookup.get(getattr(day, attr).strip())
            if recipe is not None and recipe.slot != slot:
                result.soft.append(f"{day.day} uses '{recipe.name}' (a {recipe.slot} recipe) for {slot}.")

    low, high = targets.calories * (1 - config.CALORIE_TOLERANCE), targets.calories * (1 + config.CALORIE_TOLERANCE)
    for total in day_totals(plan):
        if not low <= total["calories"] <= high:
            result.soft.append(
                f"{total['day']} totals {total['calories']} kcal; target is {targets.calories} "
                f"(allowed {round(low)}-{round(high)})."
            )
        if total["protein_g"] < config.PROTEIN_MIN_RATIO * targets.protein_g:
            result.soft.append(
                f"{total['day']} has {total['protein_g']} g protein; target is {targets.protein_g} g "
                f"(minimum {round(config.PROTEIN_MIN_RATIO * targets.protein_g)} g)."
            )
        if total["protein_g"] > config.MAX_PROTEIN_RATIO * targets.protein_g:
            result.soft.append(
                f"{total['day']} has {total['protein_g']} g protein; target is {targets.protein_g} g "
                f"(maximum balanced amount {round(config.MAX_PROTEIN_RATIO * targets.protein_g)} g)."
            )

    for recipe in plan.recipes:
        if not recipe.steps:
            result.soft.append(f"Recipe '{recipe.name}' has no steps.")
        elif len(recipe.steps) < 5:
            result.soft.append(f"Recipe '{recipe.name}' needs at least 5 detailed cooking steps.")
        for ing in recipe.ingredients:
            if ing.quantity <= 0 or ing.unit.strip().lower() not in ALLOWED_UNITS:
                result.soft.append(
                    f"Recipe '{recipe.name}': ingredient '{ing.name}' needs a positive quantity and a unit "
                    f"from {sorted(ALLOWED_UNITS)} (got {ing.quantity} {ing.unit!r})."
                )
    return result
