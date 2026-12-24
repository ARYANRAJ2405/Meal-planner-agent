"""The LangChain + Gemini side. Imports are lazy so the rest of the package (and its tests)
work without LangChain installed.

Two LLM steps, both traced by LangSmith:
  1. research agent: `create_agent` with three tools (recipes by dish, recipes by cuisine, allergen check);
  2. composer: Gemini structured output (`with_structured_output(MealPlan)`).
They are separate on purpose: tools and native structured output do not combine reliably on every
Gemini model, so the agent explores with tools and the composer formats the final answer.
"""
from __future__ import annotations

from mealplanner import config
from mealplanner.schemas import MealPlan


def message_text(message) -> str:
    """Return the text of an AI message whether content is a string or a list of content blocks."""
    content = getattr(message, "content", "")
    if isinstance(content, str):
        return content
    parts: list[str] = []
    for block in content or []:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type") == "text":
            parts.append(str(block.get("text", "")))
    return "\n".join(parts)


def _chat_model():
    from langchain_google_genai import ChatGoogleGenerativeAI

    model = config.gemini_model()
    model_args = {"model": model, "max_retries": 3}
    # Gemini 3.5 Flash may reject custom sampling settings. Other models get a moderately
    # high temperature for variety; Gemini 3.5 uses Google's supported default.
    if not model.lower().startswith("gemini-3.5"):
        model_args["temperature"] = config.MODEL_TEMPERATURE
    return ChatGoogleGenerativeAI(**model_args)


def make_research_fn(allergens: list[str] | None = None):
    from langchain.agents import create_agent
    from langchain_core.messages import HumanMessage

    from mealplanner.tools import build_tools

    llm = _chat_model()

    def research(system_prompt: str, user_prompt: str) -> str:
        agent = create_agent(model=llm, tools=build_tools(allergens), system_prompt=system_prompt)
        result = agent.invoke(
            {"messages": [HumanMessage(content=user_prompt)]},
            config={
                "recursion_limit": config.AGENT_RECURSION_LIMIT,  # hard cap on agent steps
                "run_name": "research_agent",
                "tags": ["meal-planner", "research"],
            },
        )
        return message_text(result["messages"][-1])

    return research


def make_compose_fn():
    from langchain_core.messages import HumanMessage, SystemMessage

    structured = _chat_model().with_structured_output(MealPlan)

    def compose(system_prompt: str, user_prompt: str) -> MealPlan:
        out = structured.invoke(
            [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)],
            config={"run_name": "compose_plan", "tags": ["meal-planner", "compose"]},
        )
        return out if isinstance(out, MealPlan) else MealPlan.model_validate(out)

    return compose
