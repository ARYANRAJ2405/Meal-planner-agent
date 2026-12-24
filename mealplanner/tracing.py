"""LangSmith helpers.

Tracing needs no code beyond environment variables (see env.py): once LANGSMITH_TRACING=true and
LANGSMITH_API_KEY are set, every LangChain call (agent steps, tool calls, model calls) is traced
automatically. On top of that we add:
  * a parent run, `generate_meal_plan`, so one user request is one trace with children;
  * a thumbs up/down that is attached to that run as feedback.

If langsmith is not installed, everything degrades to a no-op so the app still works.
"""
from __future__ import annotations


def traceable(*args, **kwargs):
    """`langsmith.traceable` if available, otherwise a decorator that returns the function unchanged."""
    try:
        from langsmith import traceable as _traceable
    except ImportError:
        if args and callable(args[0]):
            return args[0]
        return lambda fn: fn
    return _traceable(*args, **kwargs)


def current_run_id() -> str | None:
    """Id of the active LangSmith run, or None when tracing is off."""
    try:
        from langsmith.run_helpers import get_current_run_tree

        tree = get_current_run_tree()
        return str(tree.id) if tree is not None else None
    except Exception:
        return None


def submit_feedback(run_id: str | None, key: str, score: float, comment: str | None = None) -> bool:
    """Attach user feedback to a run. Returns False (never raises) if tracing is off or the call fails."""
    if not run_id:
        return False
    try:
        from langsmith import Client

        Client().create_feedback(run_id=run_id, key=key, score=score, comment=comment)
        return True
    except Exception:
        return False
