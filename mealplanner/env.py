"""Environment bootstrap. Call `bootstrap_env()` BEFORE importing LangChain/LangSmith code.

Reads a local .env file (if python-dotenv is installed) and, optionally, Streamlit secrets
(used on Streamlit Community Cloud), then switches LangSmith tracing on when a key exists.
"""
from __future__ import annotations

import os

SECRET_KEYS = (
    "GOOGLE_API_KEY",
    "GEMINI_API_KEY",
    "GEMINI_MODEL",
    "LANGSMITH_API_KEY",
    "LANGSMITH_PROJECT",
    "LANGSMITH_TRACING",
    "LANGSMITH_ENDPOINT",
)


def bootstrap_env(streamlit_secrets=None) -> dict:
    """Load config into os.environ and report what is available.

    Returns {"llm_key": bool, "tracing": bool, "project": str | None}.
    """
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:  # python-dotenv is optional
        pass

    # Accept a commonly copied escaped form, but always give LangSmith a valid URL.
    if os.environ.get("LANGSMITH_ENDPOINT"):
        os.environ["LANGSMITH_ENDPOINT"] = os.environ["LANGSMITH_ENDPOINT"].replace("https\\://", "https://")

    if streamlit_secrets is not None:
        try:
            for key in SECRET_KEYS:
                if key in streamlit_secrets and not os.environ.get(key):
                    os.environ[key] = str(streamlit_secrets[key])
        except Exception:  # no secrets file configured: that is fine locally
            pass

    # langchain-google-genai reads GOOGLE_API_KEY; accept GEMINI_API_KEY as an alias.
    if os.environ.get("GEMINI_API_KEY") and not os.environ.get("GOOGLE_API_KEY"):
        os.environ["GOOGLE_API_KEY"] = os.environ["GEMINI_API_KEY"]

    has_langsmith_key = bool(os.environ.get("LANGSMITH_API_KEY"))
    # Tracing is always enabled when a LangSmith key is configured. Without a key there
    # is nowhere to send traces, so the app remains functional with tracing disabled.
    tracing = has_langsmith_key
    if tracing:
        os.environ["LANGSMITH_TRACING"] = "true"
        os.environ["LANGCHAIN_TRACING_V2"] = "true"
        os.environ.setdefault("LANGSMITH_PROJECT", "meal-planner-agent")
    else:
        os.environ["LANGSMITH_TRACING"] = "false"
        os.environ["LANGCHAIN_TRACING_V2"] = "false"

    return {
        "llm_key": bool(os.environ.get("GOOGLE_API_KEY")),
        "tracing": tracing,
        "project": os.environ.get("LANGSMITH_PROJECT") if tracing else None,
    }
