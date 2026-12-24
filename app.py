"""Streamlit front end for the Meal Planner & Grocery Agent."""
import streamlit as st

st.set_page_config(page_title="Meal Planner Agent", page_icon="🥗", layout="wide")

# Environment must be loaded BEFORE importing LangChain/LangSmith code.
from mealplanner.env import bootstrap_env  # noqa: E402

try:
    _secrets = st.secrets
    _secrets.keys()  # raises if there is no secrets file; that is fine locally
except Exception:
    _secrets = None
ENV = bootstrap_env(_secrets)

import pandas as pd  # noqa: E402

from mealplanner import config  # noqa: E402
from mealplanner.grocery import build_grocery_list  # noqa: E402
from mealplanner.pipeline import PlanInputs, generate_plan  # noqa: E402
from mealplanner.plan_utils import SLOT_ATTRS, day_totals, recipes_by_id, recipe_usage  # noqa: E402
from mealplanner.targets import GOALS  # noqa: E402
from mealplanner.tracing import submit_feedback  # noqa: E402

st.title("🥗 Meal Planner & Grocery Agent")
st.caption("AI agent drafts the plan; code checks allergens and calories before you see it.")

with st.container():
    
    st.info("General nutrition guidance only, not medical advice. Check with a professional for medical needs.")

st.caption("LangSmith tracing: " + ("ON — project: " + (ENV["project"] or "meal-planner-agent") if ENV["tracing"] else "OFF — add LANGSMITH_API_KEY to enable"))

if not ENV["llm_key"]:
    st.error("No Gemini API key found. Set GOOGLE_API_KEY in a .env file or in Streamlit secrets.")
    st.stop()


@st.cache_resource(show_spinner=False)
def get_llm_functions(allergens: tuple[str, ...]):
    from mealplanner.agent import make_compose_fn, make_research_fn

    return make_research_fn(list(allergens)), make_compose_fn()


# ---------------------------------------------------------------- input form
with st.form("profile"):
    c1, c2, c3 = st.columns(3)
    sex = c1.selectbox("Gender", ["Male", "Female"], help="Needed for the BMR formula.")
    age = c2.number_input("Age", min_value=18, max_value=80, value=25)
    gym_days = c3.slider("Gym days per week", 0, 7, 4)
    c4, c5, c6 = st.columns(3)
    weight = c4.number_input("Weight (kg)", min_value=35.0, max_value=250.0, value=75.0, step=0.5)
    height = c5.number_input("Height (cm)", min_value=120.0, max_value=230.0, value=172.0, step=0.5)
    goal = c6.selectbox("Goal", list(GOALS))
    comments = st.text_area(
        "Anything you feel like eating? (optional)",
        placeholder="e.g. more North Indian food, include dal and salad, nothing too spicy",
        max_chars=config.MAX_COMMENT_CHARS,
    )
    consider_allergens = st.checkbox("consider allergerns-Aryan", value=st.session_state.get("allergens_enabled", False))
    submitted = st.form_submit_button("Create my plan", type="primary")


def run(inputs, feedback="", previous=None):
    selected_allergens = config.ALLERGENS if st.session_state.get("allergens_enabled", False) else []
    research_fn, compose_fn = get_llm_functions(tuple(selected_allergens))
    with st.spinner("Researching recipes, building and checking your plan..."):
        return generate_plan(inputs, research_fn, compose_fn, feedback=feedback, previous_plan=previous, allergens=selected_allergens)


if submitted:
    st.session_state["allergens_enabled"] = consider_allergens
    inputs = PlanInputs(sex, int(age), float(weight), float(height), int(gym_days), goal, comments, config.DEFAULT_PLAN_DAYS)
    st.session_state["inputs"] = inputs
    try:
        st.session_state["result"] = run(inputs)
        st.session_state.pop("rated", None)
    except ValueError as exc:
        st.error(str(exc))
        st.session_state.pop("result", None)
    except Exception as exc:  # model/API errors
        st.error(f"Something went wrong while contacting the model: {type(exc).__name__}: {str(exc)[:500]}")
        st.session_state.pop("result", None)

result = st.session_state.get("result")
if result is None:
    st.stop()

# ---------------------------------------------------------------- results
t = result.targets
st.subheader("Your daily targets")
m = st.columns(5)
m[0].metric("Calories", f"{t.calories} kcal")
m[1].metric("Protein", f"{t.protein_g} g")
m[2].metric("Carbs", f"{t.carbs_g} g")
m[3].metric("Fat", f"{t.fat_g} g")
m[4].metric("Maintenance", f"{t.tdee} kcal")
diff = t.calories - t.tdee
st.caption(
    f"Goal: **{t.goal}**. Your maintenance is about {t.tdee} kcal/day (BMR {t.bmr} x activity {t.activity_factor}). "
    + (f"Target is {t.calories} kcal/day, which is {abs(diff)} kcal {'below' if diff < 0 else 'above'} maintenance."
       if diff else f"Target is {t.calories} kcal/day, equal to maintenance.")
)
for note in result.warnings:
    st.warning(note)

if result.plan is None:
    st.error(result.error or "No plan was produced.")
    st.stop()

if not result.shown:
    st.error("The plan could not be made safe, so it is not shown. Problems found:")
    for v in result.validation.hard:
        st.write(f"- {v}")
    st.caption("Try again or reword your wishes.")
    st.stop()

if result.validation.soft:
    with st.expander(f"Heads-up: {len(result.validation.soft)} minor issue(s)"):
        for v in result.validation.soft:
            st.write(f"- {v}")

plan = result.plan
lookup = recipes_by_id(plan)
usage = recipe_usage(plan)
totals = {t["day"]: t for t in day_totals(plan)}


def show_recipe(r):
    """Recipe card shown inside a meal's popover."""
    st.markdown(f"### {r.name}")
    st.caption(
        f"{r.slot} · {r.calories} kcal · {r.protein_g:g} g protein · {r.carbs_g:g} g carbs · "
        f"{r.fat_g:g} g fat · {r.prep_minutes} min · 1 serving"
    )
    st.markdown("**Ingredients (per serving)**")
    for i in r.ingredients:
        st.write(f"- {i.quantity:g} {i.unit} {i.name}")
    st.markdown("**Steps**")
    for n, step in enumerate(r.steps, 1):
        st.write(f"{n}. {step}")
    st.caption("Eaten on: " + ", ".join(usage.get(r.id, [])))


st.subheader(f"Your {len(plan.days)}-day plan")
st.caption("Click a meal to see its recipe.")
widths = [1, 3, 3, 1, 1]
head = st.columns(widths)
for col, label in zip(head, ["Day", *config.MEAL_LABELS, "kcal", "Protein"]):
    col.markdown(f"**{label}**")
for day in plan.days:
    cols = st.columns(widths)
    cols[0].write(day.day)
    for col, (_, attr) in zip(cols[1:3], SLOT_ATTRS):
        recipe = lookup[getattr(day, attr)]
        with col.popover(f"{recipe.name} · {recipe.calories} kcal"):
            show_recipe(recipe)
    cols[3].write(totals[day.day]["calories"])
    cols[4].write(f"{totals[day.day]['protein_g']} g")
if plan.notes:
    st.caption(plan.notes)

# Grocery list is part of the first output, not hidden behind a tab.
st.subheader("Grocery list: everything to buy for all 14 meals")
st.caption("One combined list for the whole plan (1 serving per meal), sorted by shop section. Salt and water are not listed.")
items = build_grocery_list(plan)
gdf = pd.DataFrame([{"Category": g.category, "Item": g.name, "Amount to buy": g.display_amount()} for g in items])
st.dataframe(gdf, hide_index=True)
st.download_button("Download grocery list (CSV)", gdf.to_csv(index=False), "grocery_list.csv", "text/csv")

# ---------------------------------------------------------------- feedback loop
st.divider()
st.subheader("Want changes?")
with st.form("feedback"):
    fb = st.text_area(
        "What should I change?",
        placeholder="e.g. swap Day 3 dinner for something vegetarian; fewer repeated lunches",
        max_chars=config.MAX_FEEDBACK_CHARS,
    )
    revise = st.form_submit_button("Update plan")
if revise:
    try:
        st.session_state["result"] = run(st.session_state["inputs"], fb, plan)
        st.session_state.pop("rated", None)
        st.rerun()
    except Exception as exc:
        st.error(f"Could not update the plan: {type(exc).__name__}: {str(exc)[:500]}")

st.caption("Was this plan useful? (sent to LangSmith as feedback)")
b1, b2, _ = st.columns([1, 1, 8])
if not st.session_state.get("rated"):
    if b1.button("👍"):
        submit_feedback(result.run_id, "user_score", 1.0)
        st.session_state["rated"] = True
        st.rerun()
    if b2.button("👎"):
        submit_feedback(result.run_id, "user_score", 0.0)
        st.session_state["rated"] = True
        st.rerun()
else:
    st.success("Thanks for the feedback!")
