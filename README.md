# Meal Planner & Grocery Agent

A Streamlit app backed by a LangChain + Gemini agent. You enter your body stats, gym days, goal and optional food wishes. The app calculates your calorie and macro targets and shows a **7-day table with 2 meals a day (14 meals)**. Click any meal to open its recipe. The **grocery list appears right below the table as one combined list of everything to buy for all 14 meals** (not per meal). You can then give feedback and the plan is revised.

> **Status:** the pure-Python core (targets, validator, grocery list, guardrails, API clients, pipeline) is covered by unit tests, and `app.py` is exercised against a stub Streamlit. The real Streamlit rendering and the live Gemini / LangChain / LangSmith calls were written against the documented APIs but **have not been run end to end yet**. Do a first run locally and fix any version-specific import errors (see Troubleshooting).

## Before you run: edit your allergens

Open `mealplanner/config.py` and **replace the placeholders**:

```python
ALLERGENS = ["peanut", "shellfish"]   # EDIT ME: these are placeholders, not your real list
EXCLUDED_FOODS = []                   # optional: foods you simply dislike
MEAL_LABELS = ("Lunch", "Dinner")      # the two meals per day; change if you eat at other times
```

Supported allergen names: peanut, tree_nut, shellfish, fish, dairy, egg, gluten, soy, sesame.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # then fill in GOOGLE_API_KEY (and optionally the others)
streamlit run app.py
pytest -q                   # pip install -r requirements-dev.txt first
```

| Variable | Needed? | Notes |
|---|---|---|
| `GOOGLE_API_KEY` | yes | Gemini key from Google AI Studio |
| `GEMINI_MODEL` | no | Default `gemini-3.5-flash`. Set it if your key rejects that name |
| `LANGSMITH_API_KEY` | no | Enables tracing automatically when present |
| `LANGSMITH_PROJECT` | no | Default `meal-planner-agent` |

## Using the comments box

Comments are optional and steer the menu. The plan is designed for an Indian person: it prioritizes Indian home-style meals, salads and suitable sides, and avoids generic Western meals, beef, tuna, and canned or processed convenience foods. The agent searches TheMealDB for Indian recipes by cuisine and dish, then estimates nutrition from the recipe ingredients.

## How it works

```
Streamlit form
   |  sex, age, weight, height, gym days, goal (default: Slight weight loss), comments
   v
targets.py  (Mifflin-St Jeor + activity + goal -> kcal and macros, pure maths;
             Slight weight loss = 10% below maintenance, Lose fat = 20%, Maintain = 0, Build muscle = +10%)
   v
guardrails.py  (sanitise comments / feedback: injection, PII, length)
   v
Research agent  (create_agent + tools: TheMealDB by dish or by cuisine, allergen check)
   v
Composer  (Gemini structured output -> MealPlan with recipes defined once, referenced by day)
   v
validator.py  (allergens, exclusions, kcal +-10%, protein, units)  --retry up to 3x with the violations--+
   v                                                                                                  |
7-day table (click a meal for its recipe) + grocery list (summed in code)  <---------------------------------------------+
```

Design choices worth explaining in an interview:

- **The model proposes, code verifies.** Allergens, calories and the grocery list are never trusted to the LLM. A plan with any allergen hit is blocked, not shown.
- **Hard constraints live in code, not memory.** Allergens are config, not vector memory. Short-term state is Streamlit session state, and revisions pass the previous plan back in.
- **Two LLM steps.** Tools and native structured output do not combine reliably on every Gemini model, so a tool-using agent gathers ideas and a separate structured call formats the plan.
- **Prompt-injection defences.** Input sanitiser, `<untrusted_data>` wrapping for API text, tool outputs filtered for allergens, a host allowlist on HTTP calls, and a recursion limit of 25 on the agent.
- **Privacy in traces.** Weight, height and age are not logged to LangSmith; only goal, plan length and derived targets.

## LangSmith monitoring

Set `LANGSMITH_API_KEY` and tracing switches on automatically. Each request is one trace named `generate_meal_plan` with children for the research agent, each tool call and each Gemini call, including token counts and latency. The thumbs up/down buttons attach a `user_score` feedback to that trace. Use the LangSmith UI to inspect failures and later build a dataset from good and bad runs for evals.

## Deploying for free

1. **Streamlit Community Cloud (recommended).** Push this folder to a GitHub repo, create the app at share.streamlit.io, and paste the contents of `.streamlit/secrets.toml.example` (with real values) into *Settings > Secrets*. Free apps sleep after inactivity and wake on the next visit, and resources are limited (around 1 GB memory).
2. **Hugging Face Spaces.** Works with the Streamlit/Docker template. Free CPU hardware exists, but plan rules for Docker/Streamlit Spaces have changed, so check current terms before relying on it.
3. **Render.** Use the included `Dockerfile`. A free web service tier has existed, with cold starts after about 15 minutes idle. Confirm it is still offered.
4. **Google Cloud Run.** `docker build` and deploy. Free monthly quota is generous, but it needs a billing account.

Public deployment means anyone with the link can spend your Gemini quota. Keep the app private or add auth before sharing widely.

## Troubleshooting

- *Model not found:* set `GEMINI_MODEL` to a model your key can use.
- *Import errors from `langchain.agents`:* make sure `langchain>=1.0`; `agent.py` is the only file that touches these APIs.
- *Structured output errors:* the pipeline retries and reports an error; if it persists try a different Gemini Flash model.
- *Free-tier rate limits:* Gemini free keys allow only a handful of requests per minute. Each plan uses several calls (research, compose, retries).

## Next steps

Add a small eval set (LangSmith datasets) that checks allergen-free output, calorie accuracy and grocery-sum correctness; add LangChain `PIIMiddleware` and human-in-the-loop approval; persist favourite meals with a LangGraph Store for cross-session memory.

This is general nutrition guidance, not medical advice.
