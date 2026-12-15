from contextlib import closing
import json

import httpx
import pytest
from fastapi.testclient import TestClient

import llm_gateway.main as main
from llm_gateway.db import get_connection


@pytest.fixture(autouse=True)
def clear_cache() -> None:
    main.RESPONSE_CACHE.clear()


def test_v1_chat_logs_request_and_returns_cost(monkeypatch, tmp_path) -> None:
    db_path = tmp_path / "test_gateway.db"
    monkeypatch.setenv("LLM_GATEWAY_DB_PATH", str(db_path))
    monkeypatch.delenv("LLM_MODEL", raising=False)

    async def fake_call_provider(model: str, messages: list[dict[str, str]]) -> dict:
        assert model == "cheap-model"
        assert messages == [{"role": "user", "content": "Hello"}]
        return {
            "choices": [{"message": {"content": "Hello back!"}}],
            "usage": {"prompt_tokens": 1_000, "completion_tokens": 500},
        }

    monkeypatch.setattr(main, "call_provider", fake_call_provider)

    with TestClient(main.app) as client:
        response = client.post(
            "/v1/chat",
            json={"messages": [{"role": "user", "content": "Hello"}]},
        )

    assert response.status_code == 200
    expected_cost = 0.0002  # (1000 * 0.10 + 500 * 0.20) / 1_000_000
    assert response.json() == {
        "answer": "Hello back!",
        "model_used": "cheap-model",
        "cost": pytest.approx(expected_cost),
    }

    with closing(get_connection(db_path)) as conn:
        rows = conn.execute("SELECT * FROM request_logs").fetchall()

    assert len(rows) == 1
    row = rows[0]
    assert row["model"] == "cheap-model"
    assert row["prompt_tokens"] == 1_000
    assert row["completion_tokens"] == 500
    assert row["cost"] == pytest.approx(expected_cost)
    assert row["status"] == "success"


@pytest.mark.anyio
async def test_call_provider_uses_openai_compatible_format(monkeypatch) -> None:
    monkeypatch.setenv("LLM_BASE_URL", "https://example.test/v1/")
    monkeypatch.setenv("LLM_API_KEY", "test-secret-key")

    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["method"] = request.method
        captured["url"] = str(request.url)
        captured["authorization"] = request.headers.get("authorization")
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "ok"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            },
        )

    transport = httpx.MockTransport(handler)
    result = await main.call_provider(
        "cheap-model",
        [{"role": "user", "content": "Hi"}],
        transport=transport,
    )

    assert captured == {
        "method": "POST",
        "url": "https://example.test/v1/chat/completions",
        "authorization": "Bearer test-secret-key",
        "body": {
            "model": "cheap-model",
            "messages": [{"role": "user", "content": "Hi"}],
            "temperature": 0,
        },
    }
    assert result["choices"][0]["message"]["content"] == "ok"


@pytest.mark.anyio
async def test_call_provider_retries_twice_on_429_then_succeeds(monkeypatch) -> None:
    monkeypatch.setenv("LLM_BASE_URL", "https://example.test/v1")
    monkeypatch.setenv("LLM_API_KEY", "test-secret-key")

    sleep_delays: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleep_delays.append(delay)

    monkeypatch.setattr(main.asyncio, "sleep", fake_sleep)

    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts <= 2:
            return httpx.Response(429, request=request)
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "recovered"}}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 10},
            },
        )

    result = await main.call_provider(
        "cheap-model",
        [{"role": "user", "content": "Retry me"}],
        transport=httpx.MockTransport(handler),
    )

    assert attempts == 3
    assert len(sleep_delays) == 2
    assert 1.0 <= sleep_delays[0] <= 1.5
    assert 2.0 <= sleep_delays[1] <= 2.5
    assert result["choices"][0]["message"]["content"] == "recovered"


@pytest.mark.anyio
async def test_call_provider_401_raises_immediately_without_retry(monkeypatch) -> None:
    monkeypatch.setenv("LLM_BASE_URL", "https://example.test/v1")
    monkeypatch.setenv("LLM_API_KEY", "bad-key")

    sleep_delays: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleep_delays.append(delay)

    monkeypatch.setattr(main.asyncio, "sleep", fake_sleep)

    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(401, request=request)

    with pytest.raises(httpx.HTTPStatusError) as exc_info:
        await main.call_provider(
            "cheap-model",
            [{"role": "user", "content": "Hello"}],
            transport=httpx.MockTransport(handler),
        )

    assert exc_info.value.response.status_code == 401
    assert attempts == 1
    assert sleep_delays == []


@pytest.mark.anyio
async def test_call_provider_retries_up_to_3_times_on_timeout(monkeypatch) -> None:
    monkeypatch.setenv("LLM_BASE_URL", "https://example.test/v1")
    monkeypatch.setenv("LLM_API_KEY", "test-secret-key")
    monkeypatch.delenv("FALLBACK_MODEL", raising=False)

    sleep_delays: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleep_delays.append(delay)

    monkeypatch.setattr(main.asyncio, "sleep", fake_sleep)

    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        raise httpx.ReadTimeout("timed out", request=request)

    with pytest.raises(httpx.TimeoutException):
        await main.call_provider(
            "cheap-model",
            [{"role": "user", "content": "Timeout"}],
            transport=httpx.MockTransport(handler),
        )

    assert attempts == 4
    assert len(sleep_delays) == 3
    assert 1.0 <= sleep_delays[0] <= 1.5
    assert 2.0 <= sleep_delays[1] <= 2.5
    assert 4.0 <= sleep_delays[2] <= 4.5


def test_v1_chat_fallback_succeeds_and_logs_fallback(monkeypatch, tmp_path) -> None:
    db_path = tmp_path / "fallback.db"
    monkeypatch.setenv("LLM_GATEWAY_DB_PATH", str(db_path))
    monkeypatch.setenv("LLM_BASE_URL", "https://example.test/v1")
    monkeypatch.setenv("LLM_API_KEY", "test-secret-key")
    monkeypatch.setenv("LLM_MODEL", "cheap-model")
    monkeypatch.setenv("FALLBACK_MODEL", "strong-model")

    async def fake_sleep(_: float) -> None:
        return None

    monkeypatch.setattr(main.asyncio, "sleep", fake_sleep)

    seen_models: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_models.append(body["model"])
        if body["model"] == "cheap-model":
            return httpx.Response(503, request=request)
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "from fallback"}}],
                "usage": {"prompt_tokens": 1_000, "completion_tokens": 500},
            },
        )

    monkeypatch.setattr(main, "get_http_transport", lambda: httpx.MockTransport(handler))

    with TestClient(main.app) as client:
        response = client.post(
            "/v1/chat",
            json={"messages": [{"role": "user", "content": "Help"}]},
        )

    assert response.status_code == 200
    expected_cost = 0.001  # (1000 * 0.50 + 500 * 1.00) / 1_000_000
    assert response.json() == {
        "answer": "from fallback",
        "model_used": "strong-model",
        "cost": pytest.approx(expected_cost),
    }
    assert seen_models == [
        "cheap-model",
        "cheap-model",
        "cheap-model",
        "cheap-model",
        "strong-model",
    ]

    with closing(get_connection(db_path)) as conn:
        rows = conn.execute("SELECT * FROM request_logs").fetchall()

    assert len(rows) == 1
    row = rows[0]
    assert row["model"] == "strong-model"
    assert row["status"] == "fallback"
    assert row["route_reason"] == "primary_failed_fallback"
    assert row["cost"] == pytest.approx(expected_cost)


def test_v1_chat_fallback_fails_logs_failed_and_returns_502(monkeypatch, tmp_path) -> None:
    db_path = tmp_path / "fallback_failed.db"
    monkeypatch.setenv("LLM_GATEWAY_DB_PATH", str(db_path))
    monkeypatch.setenv("LLM_BASE_URL", "https://example.test/v1")
    monkeypatch.setenv("LLM_API_KEY", "test-secret-key")
    monkeypatch.setenv("LLM_MODEL", "cheap-model")
    monkeypatch.setenv("FALLBACK_MODEL", "strong-model")

    async def fake_sleep(_: float) -> None:
        return None

    monkeypatch.setattr(main.asyncio, "sleep", fake_sleep)

    seen_models: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_models.append(body["model"])
        return httpx.Response(500, request=request)

    monkeypatch.setattr(main, "get_http_transport", lambda: httpx.MockTransport(handler))

    with TestClient(main.app) as client:
        response = client.post(
            "/v1/chat",
            json={"messages": [{"role": "user", "content": "Help"}]},
        )

    assert response.status_code == 502
    assert seen_models == [
        "cheap-model",
        "cheap-model",
        "cheap-model",
        "cheap-model",
        "strong-model",
    ]

    with closing(get_connection(db_path)) as conn:
        rows = conn.execute("SELECT * FROM request_logs").fetchall()

    assert len(rows) == 1
    row = rows[0]
    assert row["model"] == "strong-model"
    assert row["status"] == "failed"
    assert row["route_reason"] == "primary_failed_fallback"


def test_v1_chat_cache_hit_on_identical_request(monkeypatch, tmp_path) -> None:
    db_path = tmp_path / "cache_hit.db"
    monkeypatch.setenv("LLM_GATEWAY_DB_PATH", str(db_path))
    monkeypatch.delenv("LLM_MODEL", raising=False)

    calls = 0

    async def fake_call_provider(
        model: str, messages: list[dict[str, str]], temperature: float = 0
    ) -> dict:
        nonlocal calls
        calls += 1
        return {
            "choices": [{"message": {"content": "Cached answer"}}],
            "usage": {"prompt_tokens": 1_000, "completion_tokens": 500},
        }

    monkeypatch.setattr(main, "call_provider", fake_call_provider)

    payload = {"messages": [{"role": "user", "content": "What is 2+2?"}], "temperature": 0}
    with TestClient(main.app) as client:
        first = client.post("/v1/chat", json=payload)
        second = client.post("/v1/chat", json=payload)

    assert first.status_code == 200
    assert first.json()["model_used"] == "cheap-model"
    assert first.json()["cost"] == pytest.approx(0.0002)

    assert second.status_code == 200
    assert second.json() == {
        "answer": "Cached answer",
        "model_used": "cache",
        "cost": 0.0,
    }
    assert calls == 1

    with closing(get_connection(db_path)) as conn:
        rows = conn.execute("SELECT * FROM request_logs ORDER BY id").fetchall()

    assert len(rows) == 2
    assert rows[0]["status"] == "success"
    assert rows[1]["status"] == "cache_hit"
    assert rows[1]["model"] == "cache"
    assert rows[1]["cost"] == 0.0


def test_v1_chat_temperature_1_is_never_cached(monkeypatch, tmp_path) -> None:
    db_path = tmp_path / "no_cache_temp1.db"
    monkeypatch.setenv("LLM_GATEWAY_DB_PATH", str(db_path))
    monkeypatch.delenv("LLM_MODEL", raising=False)

    calls = 0

    async def fake_call_provider(
        model: str, messages: list[dict[str, str]], temperature: float = 0
    ) -> dict:
        nonlocal calls
        calls += 1
        assert temperature == 1.0
        return {
            "choices": [{"message": {"content": f"Response #{calls}"}}],
            "usage": {"prompt_tokens": 1_000, "completion_tokens": 500},
        }

    monkeypatch.setattr(main, "call_provider", fake_call_provider)

    payload = {"messages": [{"role": "user", "content": "Be creative"}], "temperature": 1}
    with TestClient(main.app) as client:
        first = client.post("/v1/chat", json=payload)
        second = client.post("/v1/chat", json=payload)

    assert first.status_code == 200
    assert second.status_code == 200
    assert first.json()["answer"] == "Response #1"
    assert second.json()["answer"] == "Response #2"
    assert calls == 2
    assert main.RESPONSE_CACHE == {}

    with closing(get_connection(db_path)) as conn:
        rows = conn.execute("SELECT status FROM request_logs ORDER BY id").fetchall()

    assert [row["status"] for row in rows] == ["success", "success"]


def test_v1_chat_routes_code_to_strong_model_and_logs_reason(
    monkeypatch, tmp_path
) -> None:
    db_path = tmp_path / "routed_code.db"
    monkeypatch.setenv("LLM_GATEWAY_DB_PATH", str(db_path))

    seen_models: list[str] = []

    async def fake_call_provider(
        model: str, messages: list[dict[str, str]], temperature: float = 0
    ) -> dict:
        seen_models.append(model)
        return {
            "choices": [{"message": {"content": "Looks good"}}],
            "usage": {"prompt_tokens": 1_000, "completion_tokens": 500},
        }

    monkeypatch.setattr(main, "call_provider", fake_call_provider)

    with TestClient(main.app) as client:
        response = client.post(
            "/v1/chat",
            json={"messages": [{"role": "user", "content": "def add(a, b): return a + b"}]},
        )

    assert response.status_code == 200
    assert seen_models == ["strong-model"]
    assert response.json() == {
        "answer": "Looks good",
        "model_used": "strong-model",
        "cost": pytest.approx(0.001),
    }

    with closing(get_connection(db_path)) as conn:
        rows = conn.execute("SELECT * FROM request_logs").fetchall()

    assert len(rows) == 1
    assert rows[0]["model"] == "strong-model"
    assert rows[0]["route_reason"] == "has_code"
    assert rows[0]["status"] == "success"


def test_v1_chat_bypass_cache_skips_lookup_and_write(monkeypatch, tmp_path) -> None:
    db_path = tmp_path / "bypass_cache.db"
    monkeypatch.setenv("LLM_GATEWAY_DB_PATH", str(db_path))

    calls = 0

    async def fake_call_provider(
        model: str, messages: list[dict[str, str]], temperature: float = 0
    ) -> dict:
        nonlocal calls
        calls += 1
        return {
            "choices": [{"message": {"content": f"Reply #{calls}"}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 50},
        }

    monkeypatch.setattr(main, "call_provider", fake_call_provider)

    payload = {"messages": [{"role": "user", "content": "Hello"}], "temperature": 0}
    with TestClient(main.app) as client:
        # 1. Bypass cache header skips cache write
        r1 = client.post("/v1/chat", json=payload, headers={"X-Bypass-Cache": "true"})
        assert r1.status_code == 200
        assert r1.json()["answer"] == "Reply #1"
        assert main.RESPONSE_CACHE == {}

        # 2. Normal request populates cache
        r2 = client.post("/v1/chat", json=payload)
        assert r2.status_code == 200
        assert r2.json()["answer"] == "Reply #2"
        assert len(main.RESPONSE_CACHE) == 1

        # 3. Bypass cache skips lookup even though entry is cached
        r3 = client.post("/v1/chat?no_cache=true", json=payload)
        assert r3.status_code == 200
        assert r3.json()["answer"] == "Reply #3"
        assert r3.json()["model_used"] == "cheap-model"

    assert calls == 3


def test_v1_chat_route_policy_header_overrides_router(monkeypatch, tmp_path) -> None:
    db_path = tmp_path / "policy_override.db"
    monkeypatch.setenv("LLM_GATEWAY_DB_PATH", str(db_path))

    seen_models: list[str] = []

    async def fake_call_provider(
        model: str, messages: list[dict[str, str]], temperature: float = 0
    ) -> dict:
        seen_models.append(model)
        return {
            "choices": [{"message": {"content": "ok"}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 50},
        }

    monkeypatch.setattr(main, "call_provider", fake_call_provider)

    with TestClient(main.app) as client:
        r_cheap = client.post(
            "/v1/chat",
            json={"messages": [{"role": "user", "content": "def f(): pass"}]},
            headers={"X-Route-Policy": "always_cheap"},
        )
        r_strong = client.post(
            "/v1/chat",
            json={"messages": [{"role": "user", "content": "hi"}]},
            headers={"X-Route-Policy": "always_strong"},
        )

    assert r_cheap.status_code == 200
    assert r_strong.status_code == 200
    assert seen_models == ["cheap-model", "strong-model"]


@pytest.mark.anyio
async def test_call_provider_resolves_gemini_models_when_using_gemini_base_url(
    monkeypatch,
) -> None:
    monkeypatch.setenv(
        "LLM_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai"
    )
    monkeypatch.setenv("LLM_API_KEY", "test-gemini-key")
    monkeypatch.setenv("LLM_MODEL", "gemini-2.5-flash-lite")
    monkeypatch.setenv("FALLBACK_MODEL", "gemini-2.5-flash")

    sent_models: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        sent_models.append(body["model"])
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "ok"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            },
        )

    transport = httpx.MockTransport(handler)
    cheap_res = await main.call_provider(
        "cheap-model", [{"role": "user", "content": "hi"}], transport=transport
    )
    strong_res = await main.call_provider(
        "strong-model", [{"role": "user", "content": "def f(): pass"}], transport=transport
    )

    assert sent_models == ["gemini-2.5-flash-lite", "gemini-2.5-flash"]
    assert cheap_res.model_used == "gemini-2.5-flash-lite"
    assert strong_res.model_used == "gemini-2.5-flash"
