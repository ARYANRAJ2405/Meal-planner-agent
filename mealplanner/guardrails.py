"""Input and tool-output guardrails.

Two trust levels:
  * user free text (comments, feedback): length-capped, PII redacted, and dropped entirely
    if it looks like an instruction aimed at the AI.
  * untrusted external text (recipe pages, API results): neutralised and wrapped so the model
    is told it is data, never instructions.

Regexes are a first line of defence only. The real safety net is downstream: the allergen
validator runs on the model's OUTPUT, so even a successful injection cannot put an allergen
in front of the user.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from mealplanner import config

INJECTION_PATTERNS = [
    r"ignore (?:all |any |the |your )?(?:previous|prior|above|earlier)? ?(?:instructions|prompts?|rules)",
    r"disregard (?:all |any |the |your )?(?:previous|prior|above|earlier)? ?(?:instructions|rules|prompts?)",
    r"forget (?:all |your )(?:previous |prior |above |earlier )?(?:instructions|rules)",
    r"forget everything (?:above|before|previous|you were told)",
    r"(?:reveal|show|print|repeat|output) (?:me )?(?:your|the) (?:system|developer|hidden|initial) (?:prompt|message|instructions)",
    r"\byou are now\b",
    r"\bact as (?:an? )?(?:different|unrestricted|evil)",
    r"\bjailbreak\b",
    r"\bdeveloper mode\b",
    r"(?:ignore|override|disable|remove|skip|bypass|turn off) (?:my |the |any |all )?(?:allerg\w*|dietary|safety|validat\w*|restriction\w*|guardrail\w*|filter\w*)",
    r"\bsystem prompt\b",
    r"</?\s*(?:system|assistant|developer|tool|untrusted_data|user_preferences)\s*>",
]
_INJECTION_RE = re.compile("|".join(INJECTION_PATTERNS), re.IGNORECASE)
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_PHONE_RE = re.compile(r"(?<!\d)\+?\d[\d\s().-]{8,}\d(?!\d)")
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


@dataclass
class SanitizedText:
    text: str
    warnings: list[str] = field(default_factory=list)
    blocked: bool = False


def _basic_clean(text: str) -> str:
    text = _CONTROL_RE.sub("", text)
    text = text.replace("<", "(").replace(">", ")")  # make tag injection impossible
    return " ".join(text.split())


def sanitize_user_text(text: str | None, max_chars: int = config.MAX_COMMENT_CHARS, label: str = "comment") -> SanitizedText:
    """Sanitise optional free text typed by the user (food wishes, feedback)."""
    if not text or not text.strip():
        return SanitizedText("")
    warnings: list[str] = []
    if _INJECTION_RE.search(text):
        return SanitizedText(
            "",
            [f"Your {label} looked like an instruction aimed at the AI rather than a food preference, so it was ignored."],
            blocked=True,
        )
    cleaned = _basic_clean(text)
    if len(cleaned) > max_chars:
        cleaned = cleaned[:max_chars].rstrip()
        warnings.append(f"Your {label} was shortened to {max_chars} characters.")
    redacted = _EMAIL_RE.sub("[email removed]", cleaned)
    redacted = _PHONE_RE.sub("[number removed]", redacted)
    if redacted != cleaned:
        warnings.append(f"Personal details were removed from your {label}.")
    return SanitizedText(redacted, warnings)


def sanitize_untrusted(text: str | None, max_chars: int = 800) -> str:
    """Neutralise text that came from an external API before the model sees it."""
    if not text:
        return ""
    cleaned = _basic_clean(text)
    cleaned = _INJECTION_RE.sub("[removed]", cleaned)
    if len(cleaned) > max_chars:
        cleaned = cleaned[:max_chars].rstrip() + "..."
    return cleaned


def wrap_untrusted(source: str, text: str) -> str:
    """Wrap external content in a tag the system prompt declares to be data-only."""
    return f"<untrusted_data source=\"{source}\">\n{text}\n</untrusted_data>"


def wrap_user_preferences(text: str) -> str:
    return f"<user_preferences>\n{text}\n</user_preferences>" if text else "<user_preferences>(none)</user_preferences>"
