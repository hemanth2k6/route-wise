"""FastAPI application entrypoint and /v1/chat endpoint for llm-gateway."""

from __future__ import annotations

import asyncio
import hashlib
import os
import random
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException, Query

from llm_gateway.db import DEFAULT_DB_PATH, init_db, log_request
from llm_gateway.models import ChatRequest, ChatResponse
from llm_gateway.pricing import calculate_cost
from llm_gateway.router import CHEAP_MODEL, STRONG_MODEL, route

load_dotenv()

DEFAULT_MODEL = "cheap-model"
DEFAULT_BASE_URL = "https://api.openai.com/v1"
DEFAULT_TIMEOUT = 30.0
MAX_RETRIES = 3

RESPONSE_CACHE: dict[str, str] = {}


def make_cache_key(
    model: str,
    messages: list[dict[str, str]],
    temperature: float,
) -> str:
    """Compute a deterministic SHA-256 cache key for a chat request."""
    raw = model + str(messages) + str(temperature)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class ProviderResult(dict):
    """Provider JSON payload annotated with routing and status metadata."""

    def __init__(
        self,
        data: dict[str, Any],
        *,
        model_used: str,
        status: str = "success",
        route_reason: str = "default",
    ) -> None:
        super().__init__(data)
        self.model_used = model_used
        self.status = status
        self.route_reason = route_reason


def get_db_path() -> Path:
    """Resolve the configured SQLite database path."""
    return Path(os.getenv("LLM_GATEWAY_DB_PATH", str(DEFAULT_DB_PATH)))


def get_http_transport() -> httpx.AsyncBaseTransport | None:
    """Return an optional custom HTTP transport (used in tests)."""
    return None


def _is_retryable_status(status_code: int) -> bool:
    return status_code == 429 or 500 <= status_code < 600


async def _post_chat_completion(
    client: httpx.AsyncClient,
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    temperature: float = 0,
) -> dict[str, Any]:
    response = await client.post(
        f"{base_url}/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={"model": model, "messages": messages, "temperature": temperature},
    )
    response.raise_for_status()
    return response.json()


async def _call_with_retries(
    client: httpx.AsyncClient,
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    temperature: float = 0,
) -> dict[str, Any]:
    attempt = 0
    for attempt_number in range(1, MAX_RETRIES + 2):
        attempt = attempt_number
        try:
            return await _post_chat_completion(
                client, base_url, api_key, model, messages, temperature
            )
        except httpx.TimeoutException:
            if attempt > MAX_RETRIES:
                raise
        except httpx.HTTPStatusError as exc:
            if not _is_retryable_status(exc.response.status_code) or attempt > MAX_RETRIES:
                raise

        delay = (2 ** (attempt - 1)) + random.uniform(0, 0.5)
        await asyncio.sleep(delay)

    raise RuntimeError(f"Provider call failed after {attempt} attempts")


def _resolve_provider_model(model: str, base_url: str) -> str:
    if "generativelanguage.googleapis.com" not in base_url:
        return model
    if model == CHEAP_MODEL:
        return os.getenv("LLM_MODEL", "gemini-3.5-flash-lite").strip() or model
    if model == STRONG_MODEL:
        return os.getenv("FALLBACK_MODEL", "gemini-3-flash-preview").strip() or model
    return model


async def call_provider(
    model: str,
    messages: list[dict[str, str]],
    temperature: float = 0,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
) -> ProviderResult:
    """Send a chat completion request with retries and optional fallback model."""
    base_url = os.getenv("LLM_BASE_URL", DEFAULT_BASE_URL).rstrip("/")
    api_key = os.getenv("LLM_API_KEY", "")
    fallback_model = os.getenv("FALLBACK_MODEL", "").strip()
    provider_model = _resolve_provider_model(model, base_url)
    if provider_model == fallback_model:
        alternate = os.getenv("LLM_MODEL", "").strip()
        if alternate:
            fallback_model = alternate

    resolved_transport = transport if transport is not None else get_http_transport()
    client_kwargs: dict[str, Any] = {"timeout": DEFAULT_TIMEOUT}
    if resolved_transport is not None:
        client_kwargs["transport"] = resolved_transport

    start = time.perf_counter()
    async with httpx.AsyncClient(**client_kwargs) as client:
        try:
            data = await _call_with_retries(
                client, base_url, api_key, provider_model, messages, temperature
            )
            return ProviderResult(
                data,
                model_used=provider_model,
                status="success",
                route_reason="default",
            )
        except httpx.HTTPStatusError as exc:
            if not _is_retryable_status(exc.response.status_code) or not fallback_model:
                raise
        except httpx.TimeoutException:
            if not fallback_model:
                raise

        try:
            data = await _post_chat_completion(
                client, base_url, api_key, fallback_model, messages, temperature
            )
            return ProviderResult(
                data,
                model_used=fallback_model,
                status="fallback",
                route_reason="primary_failed_fallback",
            )
        except httpx.HTTPError as exc:
            latency_ms = int((time.perf_counter() - start) * 1000)
            db_path = get_db_path()
            init_db(db_path)
            log_request(
                timestamp=datetime.now(timezone.utc).isoformat(),
                model=fallback_model,
                prompt_tokens=0,
                completion_tokens=0,
                latency_ms=latency_ms,
                cost=0.0,
                status="failed",
                route_reason="primary_failed_fallback",
                db_path=db_path,
            )
            raise HTTPException(
                status_code=502,
                detail="Primary and fallback models failed",
            ) from exc


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Ensure the SQLite schema exists on startup."""
    init_db(get_db_path())
    yield


app = FastAPI(title="llm-gateway", version="0.1.0", lifespan=lifespan)


def _resolve_model_for_policy(
    messages: list[dict[str, str]],
    policy: str,
) -> tuple[str, str]:
    normalized = policy.strip().lower()
    if normalized == "router":
        return route(messages)
    if normalized == "always_cheap":
        return CHEAP_MODEL, "policy_always_cheap"
    if normalized == "always_strong":
        return STRONG_MODEL, "policy_always_strong"
    raise HTTPException(status_code=400, detail=f"Invalid route policy: {policy}")


@app.post("/v1/chat", response_model=ChatResponse)
async def chat(
    request: ChatRequest,
    no_cache: bool = Query(default=False),
    x_bypass_cache: str | None = Header(default=None),
    x_route_policy: str | None = Header(default=None),
) -> ChatResponse:
    """Forward chat messages to the routed provider and log usage."""
    messages = [message.model_dump() for message in request.messages]
    model, route_reason = _resolve_model_for_policy(
        messages, x_route_policy or "router"
    )
    skip_cache = no_cache or (x_bypass_cache or "").strip().lower() in {
        "1",
        "true",
        "yes",
    }
    cacheable = request.temperature == 0 and not skip_cache
    cache_key = (
        make_cache_key(model, messages, request.temperature) if cacheable else None
    )

    start = time.perf_counter()
    if cache_key is not None and cache_key in RESPONSE_CACHE:
        answer = RESPONSE_CACHE[cache_key]
        latency_ms = int((time.perf_counter() - start) * 1000)
        log_request(
            timestamp=datetime.now(timezone.utc).isoformat(),
            model="cache",
            prompt_tokens=0,
            completion_tokens=0,
            latency_ms=latency_ms,
            cost=0.0,
            status="cache_hit",
            route_reason="cache",
            db_path=get_db_path(),
        )
        return ChatResponse(answer=answer, model_used="cache", cost=0.0)

    if request.temperature == 0:
        provider_response = await call_provider(model, messages)
    else:
        provider_response = await call_provider(
            model, messages, temperature=request.temperature
        )
    latency_ms = int((time.perf_counter() - start) * 1000)

    actual_model = getattr(provider_response, "model_used", model)
    status = getattr(provider_response, "status", "success")
    if status == "fallback":
        route_reason = getattr(
            provider_response, "route_reason", "primary_failed_fallback"
        )

    answer = provider_response["choices"][0]["message"]["content"]
    usage = provider_response["usage"]
    prompt_tokens = int(usage["prompt_tokens"])
    completion_tokens = int(usage["completion_tokens"])

    cost = calculate_cost(actual_model, prompt_tokens, completion_tokens)

    if cache_key is not None:
        RESPONSE_CACHE[cache_key] = answer

    log_request(
        timestamp=datetime.now(timezone.utc).isoformat(),
        model=actual_model,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        latency_ms=latency_ms,
        cost=cost,
        status=status,
        route_reason=route_reason,
        db_path=get_db_path(),
    )

    return ChatResponse(answer=answer, model_used=actual_model, cost=cost)
