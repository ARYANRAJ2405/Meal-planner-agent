"""Grocery list builder: deterministic unit conversion and summing. The LLM never does this."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from mealplanner.plan_utils import day_recipe_ids, recipes_by_id
from mealplanner.schemas import MealPlan

UNIT_ALIASES = {
    "g": "g", "gr": "g", "gram": "g", "grams": "g",
    "kg": "kg", "kilogram": "kg", "kilograms": "kg",
    "ml": "ml", "milliliter": "ml", "milliliters": "ml", "millilitre": "ml", "millilitres": "ml",
    "l": "l", "liter": "l", "liters": "l", "litre": "l", "litres": "l",
    "tsp": "tsp", "teaspoon": "tsp", "teaspoons": "tsp",
    "tbsp": "tbsp", "tablespoon": "tbsp", "tablespoons": "tbsp",
    "cup": "cup", "cups": "cup",
    "pcs": "pcs", "pc": "pcs", "piece": "pcs", "pieces": "pcs", "whole": "pcs", "unit": "pcs",
    "units": "pcs", "slice": "pcs", "slices": "pcs", "clove": "pcs", "cloves": "pcs",
    "large": "pcs", "medium": "pcs", "small": "pcs",
}
# unit -> (base unit, multiplier)
TO_BASE = {
    "g": ("g", 1.0), "kg": ("g", 1000.0),
    "ml": ("ml", 1.0), "l": ("ml", 1000.0),
    "tsp": ("ml", 5.0), "tbsp": ("ml", 15.0), "cup": ("ml", 240.0),
    "pcs": ("pcs", 1.0),
}

NO_SINGULAR = {"hummus", "couscous", "asparagus", "molasses", "swiss", "lemongrass", "watercress"}

CATEGORY_KEYWORDS = [
    ("Produce", ["tomato", "onion", "garlic", "spinach", "lettuce", "kale", "carrot", "potato", "broccoli",
                 "pepper", "cucumber", "zucchini", "courgette", "mushroom", "avocado", "lemon", "lime",
                 "apple", "banana", "berry", "berries", "orange", "ginger", "cabbage", "cauliflower",
                 "celery", "herb", "cilantro", "coriander", "parsley", "basil", "mint", "pea", "bean sprout",
                 "sweet potato", "pumpkin", "beetroot", "chilli", "chili", "salad", "mango", "grape"]),
    ("Meat, fish & eggs", ["chicken", "beef", "pork", "lamb", "turkey", "egg", "salmon", "tuna", "fish",
                           "bacon", "sausage", "mince", "steak", "ham"]),
    ("Dairy & alternatives", ["milk", "cheese", "yogurt", "yoghurt", "butter", "cream", "paneer", "curd",
                              "kefir", "whey"]),
    ("Grains & bakery", ["rice", "oat", "pasta", "bread", "noodle", "quinoa", "flour", "tortilla", "wrap",
                         "couscous", "cereal", "granola", "barley", "roti", "chapati", "bun"]),
    ("Legumes & proteins", ["lentil", "chickpea", "bean", "tofu", "tempeh", "edamame", "dal", "dhal", "hummus",
                            "protein powder"]),
    ("Pantry & spices", ["oil", "salt", "pepper", "spice", "cumin", "turmeric", "paprika", "sauce", "vinegar",
                         "honey", "sugar", "stock", "broth", "seed", "nut", "powder", "paste", "syrup",
                         "mustard", "cinnamon", "masala", "curry"]),
]


@dataclass
class GroceryItem:
    category: str
    name: str
    amount: float
    unit: str  # g, ml or pcs

    def display_amount(self) -> str:
        if self.unit == "g" and self.amount >= 1000:
            return f"{self.amount / 1000:.2f} kg"
        if self.unit == "ml" and self.amount >= 1000:
            return f"{self.amount / 1000:.2f} L"
        value = round(self.amount) if self.unit in {"g", "ml"} else round(self.amount, 1)
        if isinstance(value, float) and value.is_integer():
            value = int(value)
        return f"{value} {self.unit}"


def normalize_name(name: str) -> str:
    text = name.lower().strip()
    if "(" in text:
        text = text.split("(")[0].strip()
    text = " ".join(text.replace(",", " ").split())
    if not text:
        return text
    words = text.split(" ")
    last = words[-1]
    if last not in NO_SINGULAR and len(last) > 3:
        if last.endswith("ies"):
            last = last[:-3] + "y"
        elif last.endswith(("oes", "ches", "shes", "xes", "zes", "sses")):
            last = last[:-2]
        elif last.endswith("s") and not last.endswith(("ss", "us", "is")):
            last = last[:-1]
    words[-1] = last
    return " ".join(words)


def categorize(name: str) -> str:
    lowered = name.lower()
    for category, keywords in CATEGORY_KEYWORDS:
        if any(k in lowered for k in keywords):
            return category
    return "Other"


def build_grocery_list(plan: MealPlan) -> list[GroceryItem]:
    """One serving per recipe occurrence; quantities are summed across the whole plan."""
    lookup = recipes_by_id(plan)
    totals: dict[tuple[str, str], float] = defaultdict(float)
    display: dict[tuple[str, str], str] = {}

    for day in plan.days:
        for rid in day_recipe_ids(day):
            recipe = lookup.get(rid)
            if recipe is None:
                continue
            for ing in recipe.ingredients:
                if ing.quantity <= 0:
                    continue
                key_name = normalize_name(ing.name)
                if not key_name:
                    continue
                unit = UNIT_ALIASES.get(ing.unit.strip().lower())
                if unit is None:
                    base, factor = ing.unit.strip().lower() or "pcs", 1.0  # unknown unit: keep as its own group
                else:
                    base, factor = TO_BASE[unit]
                key = (key_name, base)
                totals[key] += ing.quantity * factor
                display.setdefault(key, ing.name.strip().capitalize())

    items = [
        GroceryItem(category=categorize(key[0]), name=display[key], amount=amount, unit=key[1])
        for key, amount in totals.items()
    ]
    items.sort(key=lambda i: (i.category, i.name.lower()))
    return items
