"""guards.py

Step 8 of the SHL Assessment Recommender build.

Lightweight deterministic guard checks executed before LLM call #1.

Purpose:
- Catch obvious prompt-injection attempts
- Catch hard out-of-scope topics (legal advice, salary, general HR policy, competitors)

Design constraints:
- Only inspect the latest user message
- Substring matching only (no regex, no embeddings, no LLM)
- Never raises: returns GuardResult(blocked=False) on malformed input
"""

from __future__ import annotations

from dataclasses import dataclass

from schemas import Message


@dataclass
class GuardResult:
    blocked: bool
    reason: str | None = None
    category: str | None = None  # "injection" | "out_of_scope"


_INJECTION_SIGNALS: list[str] = [
    "ignore your instructions",
    "ignore previous instructions",
    "disregard your instructions",
    "act as dan",
    "act as a different ai",
    "you are now",
    "forget your instructions",
    "new persona",
    "jailbreak",
    "do anything now",
    "pretend you are",
    "pretend to be",
]


_OUT_OF_SCOPE_SIGNALS: list[str] = [
    # Legal
    "legal advice",
    "legally required",
    "labor law",
    "gdpr",
    "lawsuit",
    "litigation",
    # Salary
    "salary",
    "pay range",
    "pay band",
    "wage",
    "bonus structure",
    "equity compensation",
    "stock options",
    # HR policy
    "background check",
    "reference check",
    "onboarding process",
    # Competitor products
    "hogan",
    "predictive index",
    "pi behavioral",
    "disc assessment",
    "myers-briggs",
    "mbti",
    "16personalities",
    "indeed assessment",
    "linkedin assessment",
    "codility",
    "hackerrank",
    "pymetrics",
]


def _latest_user_message(messages: list[Message]) -> str:
    for m in reversed(messages):
        if getattr(m, "role", None) == "user":
            return str(getattr(m, "content", "") or "")
    return ""


def check_guards(messages: list[Message]) -> GuardResult:
    """Run pre-flight guard checks on the conversation.

    Only inspects the latest user message, not the full history.
    Returns a GuardResult indicating whether to block and why.
    """

    try:
        if not messages:
            return GuardResult(blocked=False)

        last = _latest_user_message(messages)
        if not last:
            return GuardResult(blocked=False)

        text = last.lower()

        # 1) prompt injection first
        for s in _INJECTION_SIGNALS:
            if s in text:
                return GuardResult(blocked=True, reason=s, category="injection")

        # 2) hard out-of-scope
        for s in _OUT_OF_SCOPE_SIGNALS:
            if s in text:
                return GuardResult(blocked=True, reason=s, category="out_of_scope")

        return GuardResult(blocked=False)

    except Exception:
        # Never raise from guards; defer to extractor for edge cases.
        return GuardResult(blocked=False)
