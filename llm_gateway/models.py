"""Pydantic models for the /v1/chat API contract."""

from __future__ import annotations

from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    """Single message in a chat conversation."""

    role: str = Field(..., min_length=1)
    content: str


class ChatRequest(BaseModel):
    """Request payload for /v1/chat."""

    messages: list[ChatMessage] = Field(..., min_length=1)
    temperature: float = Field(default=0, ge=0.0, le=2.0)


class ChatResponse(BaseModel):
    """Response payload for /v1/chat."""

    answer: str
    model_used: str
    cost: float = Field(..., ge=0.0)
