"""schemas.py

Step 2 of the SHL Assessment Recommender build.

This module defines the **non-negotiable** request/response contracts enforced
by the automated evaluator.

No other project modules are imported here. All other modules must treat these
models as the single source of truth.
"""

from __future__ import annotations

import re
from typing import ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


_TEST_TYPE_RE: re.Pattern[str] = re.compile(r"^[A-Z](,[A-Z])*$")


class Message(BaseModel):
    """A single chat message in the conversation history."""

    role: Literal["user", "assistant"]
    content: str

    @field_validator("content", mode="before")
    @classmethod
    def _strip_content(cls, v: object) -> object:
        if isinstance(v, str):
            return v.strip()
        return v

    @field_validator("content")
    @classmethod
    def _non_empty_content(cls, v: str) -> str:
        if not v:
            raise ValueError("Message.content must be a non-empty string")
        return v


class ChatRequest(BaseModel):
    """Incoming /chat request payload."""

    messages: list[Message]

    model_config: ClassVar[ConfigDict] = ConfigDict(
        json_schema_extra={
            "example": {
                "messages": [
                    {"role": "user", "content": "I need assessments for a sales role."}
                ]
            }
        }
    )

    @model_validator(mode="after")
    def _validate_messages(self) -> "ChatRequest":
        if not self.messages:
            raise ValueError("ChatRequest.messages must be a non-empty list")

        if self.messages[0].role != "user":
            raise ValueError("ChatRequest.messages must start with a user message")

        prev_role: str | None = None
        for i, m in enumerate(self.messages):
            if prev_role is not None and m.role == prev_role:
                raise ValueError(
                    "ChatRequest.messages roles must alternate; found two consecutive "
                    f"'{m.role}' messages at index {i-1} and {i}"
                )
            prev_role = m.role

        return self


class Recommendation(BaseModel):
    """One recommended SHL assessment (catalog-grounded)."""

    name: str
    url: str
    test_type: str

    @field_validator("name", "url", mode="before")
    @classmethod
    def _strip_strings(cls, v: object) -> object:
        if isinstance(v, str):
            return v.strip()
        return v

    @field_validator("name")
    @classmethod
    def _non_empty_name(cls, v: str) -> str:
        if not v:
            raise ValueError("Recommendation.name must be a non-empty string")
        return v

    @field_validator("url")
    @classmethod
    def _non_empty_url(cls, v: str) -> str:
        if not v:
            raise ValueError("Recommendation.url must be a non-empty string")
        return v

    @field_validator("test_type", mode="before")
    @classmethod
    def _strip_test_type(cls, v: object) -> object:
        if isinstance(v, str):
            return v.strip()
        return v

    @field_validator("test_type")
    @classmethod
    def _validate_test_type(cls, v: str) -> str:
        if not v:
            raise ValueError("Recommendation.test_type must be a non-empty string")
        if not _TEST_TYPE_RE.fullmatch(v):
            raise ValueError(
                "Recommendation.test_type must match pattern '^[A-Z](,[A-Z])*$'"
            )
        return v


class ChatResponse(BaseModel):
    """Outgoing /chat response payload."""

    reply: str
    recommendations: list[Recommendation] = Field(default_factory=list)
    end_of_conversation: bool = False

    model_config: ClassVar[ConfigDict] = ConfigDict(
        json_schema_extra={
            "example": {
                "reply": "Based on your role, here are suitable assessments.",
                "recommendations": [
                    {
                        "name": "Example Assessment",
                        "url": "https://example.com/assessment",
                        "test_type": "P",
                    }
                ],
                "end_of_conversation": False,
            }
        }
    )

    @field_validator("reply", mode="before")
    @classmethod
    def _strip_reply(cls, v: object) -> object:
        if isinstance(v, str):
            return v.strip()
        return v

    @field_validator("reply")
    @classmethod
    def _non_empty_reply(cls, v: str) -> str:
        if not v:
            raise ValueError("ChatResponse.reply must be a non-empty string")
        return v

    @field_validator("recommendations")
    @classmethod
    def _recommendations_not_none(cls, v: list[Recommendation]) -> list[Recommendation]:
        # If None comes in, pydantic will typically error before here; keep the message explicit.
        if v is None:  # type: ignore[comparison-overlap]
            raise ValueError("ChatResponse.recommendations must be a list, not None")
        return v

    @model_validator(mode="after")
    def _validate_response(self) -> "ChatResponse":
        if len(self.recommendations) > 10:
            raise ValueError("ChatResponse.recommendations must not exceed 10 items")
        if self.end_of_conversation and len(self.recommendations) == 0:
            raise ValueError(
                "ChatResponse.end_of_conversation cannot be True when recommendations is empty"
            )
        return self


def make_clarify_response(reply: str) -> ChatResponse:
    """Return a schema-valid response for clarifying turns.

    recommendations=[], end_of_conversation=False.
    """

    return ChatResponse(reply=reply, recommendations=[], end_of_conversation=False)


def make_eoc_response(reply: str, recommendations: list[Recommendation]) -> ChatResponse:
    """Return a schema-valid end-of-conversation response.

    Raises ValueError if recommendations is empty.
    """

    if not recommendations:
        raise ValueError("make_eoc_response requires a non-empty recommendations list")
    return ChatResponse(reply=reply, recommendations=recommendations, end_of_conversation=True)


def get_turn_count(messages: list[Message]) -> int:
    """Return the number of user turns in the conversation."""

    return sum(1 for m in messages if m.role == "user")
