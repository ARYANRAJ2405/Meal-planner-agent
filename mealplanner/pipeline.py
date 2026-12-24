"""Orchestration: research (tool-calling agent) -> compose (structured output) -> validate -> retry.

The LLM steps are injected as plain callables (`research_fn`, `compose_fn`), so this module has no
LangChain dependency and its whole control flow is unit-tested with fakes.

    research_fn(system_prompt, user_prompt) -> str       # the tool-calling agent
    compose_fn(system_prompt, user_prompt)  -> MealPlan  # Gemini structured output
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from pydantic import ValidationError

from mealplanner import config
from mealplanner.guardrails import sanitize_user_text
from mealplanner.plan_utils import normalize_plan
from mealplanner.prompts import (
    build_compose_prompt,
    build_research_prompt,
    compose_system_prompt,
    research_system_prompt,
)
from mealplanner.schemas import MealPlan
from mealplanner.targets import Targets, compute_targets
from mealplanner.tracing import current_run_id, traceable
from mealplanner.validator import ValidationResult, validate_plan

ResearchFn = Callable[[str, str], str]
ComposeFn = Callable[[str, str], MealPlan]


@dataclass
class PlanInputs:
    sex: str
    age: int
    weight_kg: float
    height_cm: float
    gym_days: int
    goal: str
    comments: str = ""
    plan_days: int = config.DEFAULT_PLAN_DAYS


@dataclass
class PlanResult:
    targets: Targets
    plan: MealPlan | None
    validation: ValidationResult | None
    attempts: int
    brief: str = ""
    warnings: list[str] = field(default_factory=list)
    run_id: str | None = None
    error: str | None = None

    @property
    def shown(self) -> bool:
        """The plan may be displayed only if it exists and has no hard violation."""
        return self.plan is not None and self.validation is not None and self.validation.ok


def _trace_inputs(raw: dict) -> dict:
    """What LangSmith records as the run input. Raw body measurements are deliberately left out."""
    try:
        inputs: PlanInputs = raw["inputs"]
        return {
            "goal": inputs.goal,
            "gym_days": inputs.gym_days,
            "plan_days": inputs.plan_days,
            "has_comments": bool(inputs.comments),
            "is_revision": raw.get("previous_plan") is not None,
            "feedback": (raw.get("feedback") or "")[: config.MAX_FEEDBACK_CHARS],
        }
    except Exception:
        return {}


def _trace_outputs(result: PlanResult) -> dict:
    try:
        return {
            "shown": result.shown,
            "attempts": result.attempts,
            "hard_violations": result.validation.hard if result.validation else [],
            "soft_violations": result.validation.soft if result.validation else [],
            "num_recipes": len(result.plan.recipes) if result.plan else 0,
            "target_kcal": result.targets.calories,
            "error": result.error,
        }
    except Exception:
        return {}


@traceable(
    name="generate_meal_plan",
    run_type="chain",
    tags=["meal-planner"],
    process_inputs=_trace_inputs,
    process_outputs=_trace_outputs,
)
def generate_plan(
    inputs: PlanInputs,
    research_fn: ResearchFn,
    compose_fn: ComposeFn,
    feedback: str = "",
    previous_plan: MealPlan | None = None,
    allergens: list[str] | None = None,
    excluded: list[str] | None = None,
    max_attempts: int | None = None,
) -> PlanResult:
    """Create a plan, or revise `previous_plan` according to `feedback`."""
    allergens = config.ALLERGENS if allergens is None else allergens
    excluded = config.EXCLUDED_FOODS if excluded is None else excluded
    max_attempts = max_attempts or config.MAX_COMPOSE_ATTEMPTS

    targets = compute_targets(inputs.weight_kg, inputs.height_cm, inputs.age, inputs.sex, inputs.goal, inputs.gym_days)
    days = max(config.MIN_PLAN_DAYS, min(config.MAX_PLAN_DAYS, inputs.plan_days))
    run_id = current_run_id()

    warnings: list[str] = list(targets.notes)
    comment = sanitize_user_text(inputs.comments, config.MAX_COMMENT_CHARS, "food wishes")
    warnings += comment.warnings
    fb = sanitize_user_text(feedback, config.MAX_FEEDBACK_CHARS, "feedback")
    warnings += fb.warnings

    # A revision whose feedback was empty or rejected makes no model call: re-check and return the old plan.
    if previous_plan is not None and not fb.text:
        plan = normalize_plan(previous_plan)
        validation = validate_plan(plan, targets, days, allergens, excluded)
        return PlanResult(targets, plan, validation, attempts=0, warnings=warnings, run_id=run_id)

    # ---- Step 1: research agent (tool calling) -------------------------------------------
    brief = ""
    try:
        brief = research_fn(
            research_system_prompt(allergens, excluded),
            build_research_prompt(targets, days, comment.text, fb.text, previous_plan),
        )
    except Exception as exc:  # research is helpful but optional
        warnings.append(f"The research step failed ({type(exc).__name__}); the plan was composed without recipe ideas.")

    # ---- Step 2: compose -> validate -> retry --------------------------------------------
    system = compose_system_prompt(allergens, excluded)
    current = previous_plan
    violations: list[str] = []
    best: tuple[int, int, MealPlan, ValidationResult] | None = None
    last_error: str | None = None
    attempts = 0

    for attempt in range(1, max_attempts + 1):
        attempts = attempt
        user = build_compose_prompt(targets, days, comment.text, brief, fb.text, current, violations)
        try:
            raw_plan = compose_fn(system, user)
        except (ValidationError, ValueError) as exc:
            last_error = f"The model returned an invalid structure: {str(exc)[:200]}"
            violations = [last_error]
            continue

        plan = normalize_plan(raw_plan)
        validation = validate_plan(plan, targets, days, allergens, excluded)
        score = (len(validation.hard), len(validation.soft))
        if best is None or score < (best[0], best[1]):
            best = (score[0], score[1], plan, validation)
        if validation.clean:
            break
        violations = validation.all
        current = plan  # next attempt repairs this plan instead of starting over

    if best is None:
        return PlanResult(
            targets, None, None, attempts, brief, warnings, run_id,
            error=last_error or "The model did not return a plan.",
        )
    return PlanResult(targets, best[2], best[3], attempts, brief, warnings, run_id)
