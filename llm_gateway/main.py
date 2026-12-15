"""FastAPI application entrypoint and /v1/chat endpoint for llm-gateway."""

from __future__ import annotations

import os
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI

from llm_gateway.db import DEFAULT_DB_PATH, init_db, log_request
from llm_gateway.models import ChatRequest, ChatResponse
from llm_gateway.pricing import calculate_cost

load_dotenv()

DEFAULT_MODEL = "cheap-model"
DEFAULT_BASE_URL = "https://api.openai.com/v1"


def get_db_path() -> Path:
    """Resolve the configured SQLite database path."""
    return Path(os.getenv("LLM_GATEWAY_DB_PATH", str(DEFAULT_DB_PATH)))


async def call_provider(
    model: str,
    messages: list[dict[str, str]],
    *,
    transport: httpx.AsyncBaseTransport | None = None,
) -> dict[str, Any]:
    """Send a chat completion request to an OpenAI-compatible provider."""
    load_dotenv()
    base_url = os.getenv("LLM_BASE_URL", DEFAULT_BASE_URL).rstrip("/")
    api_key = os.getenv("LLM_API_KEY", "")

    client_kwargs: dict[str, Any] = {}
    if transport is not None:
        client_kwargs["transport"] = transport

    async with httpx.AsyncClient(**client_kwargs) as client:
        response = await client.post(
            f"{base_url}/chat/completions",
            headers={"Authorization": f"Bearer {api_key}"},
            json={"model": model, "messages": messages, "temperature": 0},
        )
        response.raise_for_status()
        return response.json()


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Ensure the SQLite schema exists on startup."""
    init_db(get_db_path())
    yield


app = FastAPI(title="llm-gateway", version="0.1.0", lifespan=lifespan)


@app.post("/v1/chat", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse:
    """Forward chat messages to the configured provider and log usage."""
    model = os.getenv("LLM_MODEL", DEFAULT_MODEL)
    messages = [message.model_dump() for message in request.messages]

    start = time.perf_counter()
    provider_response = await call_provider(model, messages)
    latency_ms = int((time.perf_counter() - start) * 1000)

    answer = provider_response["choices"][0]["message"]["content"]
    usage = provider_response["usage"]
    prompt_tokens = int(usage["prompt_tokens"])
    completion_tokens = int(usage["completion_tokens"])

    cost = calculate_cost(model, prompt_tokens, completion_tokens)

    log_request(
        timestamp=datetime.now(timezone.utc).isoformat(),
        model=model,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        latency_ms=latency_ms,
        cost=cost,
        status="success",
        route_reason="default",
        db_path=get_db_path(),
    )

    return ChatResponse(answer=answer, model_used=model, cost=cost)
