"""generator.py

Step 6 of the SHL Assessment Recommender build.

This module performs LLM call #2: generating the conversational `reply` string
ONLY.

Hard rules enforced by design and post-processing:
- Never generate URLs.
- Never invent or reference assessment names not provided in the prompt context.
- No markdown formatting.
- Must always return a non-empty string (fallbacks on provider failure).

Providers:
- Primary: Groq llama-3.1-8b-instant (OpenAI-compatible)
- Fallback: Nemotron Nano 9B via OpenRouter
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any

import httpx

from extractor import Constraints, IntentState
from schemas import Message


logger = logging.getLogger(__name__)


_SYSTEM_PROMPT = """You are an SHL assessment expert helping hiring managers select the right assessments.

Scope:
- You only help with SHL assessment selection.
- Do NOT give legal advice, general HR advice, salary guidance, or opinions outside assessment selection. Stick to the catalogue only.

Grounding:
- If assessment catalog data is provided to you in the prompt, your reply MUST be grounded only in that data.
- Do NOT invent assessment names, features, capabilities, or URLs.

Style:
- Be concise and professional.
- No bullet points unless the user explicitly asks for comparison.
- No markdown. No headers.
- Clarifying/refusal turns: 1–4 sentences.
- Recommendation turns: 2–6 sentences.

Safety:
- Never generate URLs. URLs are provided separately.

CRITICAL OUTPUT RULES:
- Maximum 1 sentence for recommendation turns.
- NEVER list assessment names in the reply.
- NEVER explain or justify individual assessments.
- NEVER repeat information already in the structured list.
- The reply is an introduction only. Example: "Here are the top matches for your requirements." That is enough.
"""


def _get_last_user_message(messages: list[Message]) -> str:
    """Return content of the most recent user message."""

    for m in reversed(messages):
        if m.role == "user":
            return m.content
    return ""


def _truncate(text: str, max_len: int) -> str:
    t = (text or "").strip()
    if len(t) <= max_len:
        return t
    return t[: max_len - 1].rstrip() + "…"


def _format_catalog_context(items: list[dict[str, Any]]) -> str:
    """Format catalog items into compact context lines for the LLM."""

    if not items:
        return "(no assessments)"

    lines: list[str] = []
    for it in items:
        name = str(it.get("name", "")).strip()
        test_type = str(it.get("test_type", "")).strip()
        desc = _truncate(str(it.get("description", "")).strip(), 120)
        duration_display = str(it.get("duration_display", "")).strip()

        # Keep this single-line and compact.
        lines.append(f"- {name} ({test_type}): {desc}. Duration: {duration_display}.")

    return "\n".join(lines)


async def _call_groq_reply(system_prompt: str, user_prompt: str, timeout_s: float) -> str:
    """Call Groq llama-3.1-8b-instant for reply generation."""

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not set")

    url = "https://api.groq.com/openai/v1/chat/completions"
    body = {
        "model": "llama-3.1-8b-instant",
        "temperature": 0.2,
        "max_tokens": 150,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    headers = {"Authorization": f"Bearer {api_key}"}

    async with httpx.AsyncClient(timeout=timeout_s) as client:
        r = await client.post(url, headers=headers, json=body)
        if r.status_code >= 400:
            raise RuntimeError(f"Groq HTTP {r.status_code}: {r.text}")
        data = r.json()
        try:
            return data["choices"][0]["message"]["content"]
        except Exception as e:
            raise RuntimeError(f"Unexpected Groq response: {data}") from e


async def _call_nemotron_reply(system_prompt: str, user_prompt: str, timeout_s: float) -> str:
    """Call Nemotron Nano 9B via OpenRouter for reply generation."""

    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY is not set")

    url = "https://openrouter.ai/api/v1/chat/completions"
    body = {
        "model": "nvidia/nemotron-nano-9b-v2:free",
        "temperature": 0.2,
        "max_tokens": 150,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://shl-assessment-recommender.onrender.com",
        "X-OpenRouter-Title": "SHL Assessment Recommender",
    }

    async with httpx.AsyncClient(timeout=timeout_s) as client:
        r = await client.post(url, headers=headers, json=body)
        if r.status_code >= 400:
            raise RuntimeError(f"Nemotron HTTP {r.status_code}: {r.text}")
        data = r.json()
        try:
            return data["choices"][0]["message"]["content"]
        except Exception as e:
            raise RuntimeError(f"Unexpected Nemotron response: {data}") from e


def _fallback_reply(state: IntentState, constraints: Constraints) -> str:
    """State-appropriate non-empty fallback reply."""

    if state == IntentState.VAGUE:
        return constraints.clarifying_question or "What role is this assessment for?"
    if state == IntentState.REFUSE:
        return "I can only help with SHL assessment selection."
    if state == IntentState.COMPARE:
        return "I wasn't able to retrieve a comparison right now. Please try again."
    if state == IntentState.READY:
        return "Here are the recommended assessments based on your requirements."
    if state == IntentState.CONFIRM:
        return "Your shortlist has been confirmed."
    return "How can I help with SHL assessment selection?"


def _postprocess_reply(text: str) -> str:
    """Strip unsafe/undesired formatting and URLs."""

    t = (text or "").strip()

    # Safety net: do not allow SHL URLs in reply.
    if "https://www.shl.com" in t:
        logger.warning("Stripping SHL URL from generated reply")
        t = t.replace("https://www.shl.com", "").strip()

    # Safety net: discourage markdown-like formatting.
    t = t.strip(" \t\n\r#*-_")

    # Collapse excessive whitespace.
    t = " ".join(t.split())

    return t


def _build_user_prompt(
    messages: list[Message],
    state: IntentState,
    constraints: Constraints,
    retrieved_items: list[dict[str, Any]],
) -> str:
    """Build the state-specific user prompt for reply generation."""

    last_user = _get_last_user_message(messages)

    if state == IntentState.VAGUE:
        q = constraints.clarifying_question or "What role is this assessment for?"
        return (
            "The hiring manager has not provided enough context to recommend. "
            "Ask the following clarifying question naturally, as part of a conversational response:\n"
            f"'{q}'\n"
            "Do not recommend any assessments yet."
        )

    if state == IntentState.REFUSE:
        return (
            "The user has asked something outside your scope:\n"
            f"'{last_user}'\n"
            "Decline politely. Explain you can only help with SHL assessment selection. "
            "One to two sentences maximum."
        )

    if state == IntentState.COMPARE:
        ctx = _format_catalog_context(retrieved_items)
        return (
            f"The user wants to compare: {constraints.compare_subjects}\n"
            "Here is the catalog data for those assessments:\n"
            f"{ctx}\n"
            "Provide a grounded comparison based only on this catalog data. "
            "Do not invent capabilities not described here."
        )

    if state == IntentState.READY:
        ctx = _format_catalog_context(retrieved_items)
        return (
            "Based on this context, you are recommending the following assessments (URLs are provided separately — do not generate them):\n"
            f"{ctx}\n"
            "Write exactly ONE sentence introducing the shortlist. "
            "Do not name any assessments. Do not explain them. "
            "Do not add context. Just a single intro sentence."
        )

    if state == IntentState.CONFIRM:
        return (
            "The user has confirmed the shortlist. Write a brief closing statement (1-2 sentences) "
            "that confirms the final selection and offers to help further if needed. Do not list assessments."
        )

    # Should not happen; keep safe.
    return "Reply to the user about SHL assessment selection."


async def generate_reply(
    messages: list[Message],
    state: IntentState,
    constraints: Constraints,
    retrieved_items: list[dict[str, Any]],
) -> str:
    """Generate the conversational reply for the current turn.

    Returns a non-empty string in all cases.
    On LLM failure, returns a safe fallback string rather than raising.
    """

    user_prompt = _build_user_prompt(messages, state, constraints, retrieved_items)
    timeout_s = 15.0

    raw: str | None = None

    # Primary: Groq
    try:
        raw = await _call_groq_reply(_SYSTEM_PROMPT, user_prompt, timeout_s=timeout_s)
        reply = _postprocess_reply(raw)
        if reply:
            return reply
    except Exception as e:
        logger.warning("Groq reply generation failed: %s", e)

    # Fallback: Nemotron
    try:
        raw = await _call_nemotron_reply(_SYSTEM_PROMPT, user_prompt, timeout_s=timeout_s)
        reply = _postprocess_reply(raw)
        if reply:
            return reply
    except Exception as e:
        logger.warning("Nemotron reply generation failed: %s", e)

    # Final fallback: deterministic
    return _postprocess_reply(_fallback_reply(state, constraints))
