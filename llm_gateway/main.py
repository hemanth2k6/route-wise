"""FastAPI application entrypoint for llm-gateway.

LLM call and endpoint logic are intentionally not implemented yet.
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI

from llm_gateway.db import init_db


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Ensure the SQLite schema exists on startup."""
    init_db()
    yield


app = FastAPI(title="llm-gateway", version="0.1.0", lifespan=lifespan)
