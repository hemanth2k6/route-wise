# route-wise (`llm-gateway`)

A lightweight FastAPI gateway for OpenAI-compatible LLM APIs with rule-based tier routing, bounded retries and model fallback, exact-match response caching, SQLite cost/latency telemetry, a framework-free tool-using agent loop, and a reproducible evaluation harness.

---

## The Problem

Calling LLM providers directly from application code creates four recurring issues:

- **Cost vs. capability mismatch:** Sending every prompt to a strong model overpays for simple lookups; sending every prompt to a small model hurts reliability on code, reasoning, and long context.
- **Transient upstream failures:** HTTP `429`, `5xx`, and timeout errors either fail immediately or trigger aggressive retries without backoff, jitter, or fallback.
- **Duplicate inference spend:** Repeated deterministic calls (`temperature=0`) re-bill upstream tokens without a request-level cache.
- **No centralized observability:** Without a gateway boundary, teams lack unified per-request model, token, latency, status, routing, and USD cost tracking—and vendor model names leak across callers.

`route-wise` sits behind a single OpenAI-compatible `POST /v1/chat` endpoint with minimal dependencies so every routing rule, retry branch, fallback path, and cost calculation stays small, auditable, and testable.

---

## Features

- **Zero-overhead tier routing.** Evaluates deterministic rules (`has_code`, `hard_keyword`, `long_context`, `simple_short`) in strict precedence order using logical aliases (`cheap-model`, `strong-model`)—no classifier LLM call or extra latency.
- **Bounded retries & bidirectional fallback.** Retries HTTP `429`, `5xx`, and timeouts up to `3` times (`4` total attempts, `30.0s` per-attempt timeout) with exponential backoff plus jitter (`1.0–1.5s`, `2.0–2.5s`, `4.0–4.5s`). Fails fast on non-retryable `4xx` errors; makes one fallback call on exhausted retryable failures (switching to `LLM_MODEL` if resolved primary equals `FALLBACK_MODEL` on Gemini URLs) before logging `failed` and returning HTTP `502`.
- **Exact-match response caching.** SHA-256 in-memory caching applies only when `temperature == 0` and neither `?no_cache=true` nor `X-Bypass-Cache: true` is set, returning `model_used="cache"` at `$0.00` cost.
- **Per-request SQLite telemetry.** Logs `model_used`, tokens, `latency_ms`, `status`, `route_reason`, and USD cost calculated from the *actual* serving model (including fallbacks) into `request_logs`.
- **Framework-free tool-using agent.** [`llm_gateway/agent.py`](llm_gateway/agent.py) caps turns (`MAX_ITERATIONS = 6`), calls `POST /v1/chat` in-process via `httpx.ASGITransport`, parses JSON actions, and executes a local `lookup()` tool plus an `ast`-based `calculator()` (no `eval`).
- **Reproducible eval & CI.** 50 `pytest` unit and integration tests across 7 modules run on Python `3.12` via GitHub Actions on every push. [`eval.py`](eval.py) benchmarks `always_cheap`, `always_strong`, and `router` sequentially with caching disabled.

---

## Benchmarks

Evaluated across **20 tasks** in [`tasks.json`](tasks.json) (8 easy, 8 medium, 4 hard) with `temperature=0` and `X-Bypass-Cache: true` (`gemini-3.1-flash-lite` as `cheap-model`, `gemini-3.5-flash-lite` as `strong-model`/fallback). Summary metrics come from committed `eval_*.json` artifacts; operational telemetry comes from the matching local SQLite `request_logs` run (`p50`/`p95` linearly interpolated).

| Policy | Passed | Tool / Step Score | Total Cost (Cost/Task) | Calls | Tokens (In / Out) | `p50` / `p95` / Max Latency | Route Breakdown |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `always_cheap` | 20/20 (100%) | 1.00 / 1.00 | `$0.003579` (`$0.000179`) | 55 | `8,845` / `912` | `1,131` / `34,817` / `65,101 ms` | 55 `policy_always_cheap` |
| `router` | 20/20 (100%) | 0.95 / 1.00 | `$0.003644` (`$0.000182`) | 54 | `8,621` / `898` | `1,474` / `48,194` / `130,302 ms` | 49 `simple_short`, 4 `hard_keyword`, 1 `primary_failed_fallback` |
| `always_strong` | 20/20 (100%) | 0.95 / 0.95 | `$0.004957` (`$0.000248`) | 55 | `8,848` / `921` | `1,208` / `5,552` / `6,519 ms` | 55 `policy_always_strong` |

- **vs. `always_strong`:** `router` cut total cost by **`26.5%`** while matching `20/20` pass rate and improving avg step score (`1.00` vs. `0.95`).
- **vs. `always_cheap`:** `router` cost **`1.8%` more** because `always_cheap` already solved all 20 arithmetic/lookup tasks, while `router` escalated 4 hard-keyword turns plus 1 fallback (`$0.30/$2.50` vs. `$0.25/$1.50` per 1M tokens).
- **Tail latency:** Elevated `p95`/`max` on `always_cheap` and `router` reflect upstream `429`/timeout retries—including one recovered fallback call (`130.3s`) in `router`.

![Policy Cost vs Pass Rate](results.png)

---

## Architecture

```mermaid
flowchart LR
    Client["Client / Agent (ASGITransport)"] -->|"POST /v1/chat"| API["FastAPI Gateway"]
    API --> Router["Rule Router (router.py)"]
    Router -->|"temp == 0 & cache enabled"| Cache["In-Memory SHA-256 Cache"]
    Router -->|"miss / bypass"| Upstream["call_provider (httpx)"]
    Upstream -->|"3 retries + 1 fallback"| LLM["OpenAI-Compatible Provider"]
    Cache --> Log["Pricing & SQLite Logger"]
    Upstream --> Log
    Log --> DB[("SQLite (request_logs)")]
```

**Rule precedence (`router` policy):**
1. `has_code` — last `user` message contains `"def "`, `"function "`, `"class "`, `"import "`, or `` "```" `` → `strong-model`.
2. `hard_keyword` — case-insensitive match in last `user` message for `"analyze"`, `"prove"`, `"step by step"`, `"derive"`, or `"explain why"` → `strong-model`.
3. `long_context` — total characters across all messages `> 2000` → `strong-model`.
4. `simple_short` — default → `cheap-model`.

---

## Tech Stack

| Layer | Technology |
| --- | --- |
| API & Validation | Python `3.10+` (`3.12-slim`), FastAPI, Uvicorn, Pydantic v2 |
| HTTP & Agent | `httpx` (upstream calls, `ASGITransport`, `MockTransport`), stdlib `ast` / `operator` |
| Persistence & Cache | SQLite (`sqlite3`), in-memory SHA-256 (`hashlib`) |
| Config & Plotting | `python-dotenv`, `matplotlib` |
| QA & Packaging | `pytest`, GitHub Actions, Docker (port `3000`) |

---

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env      # set LLM_BASE_URL, LLM_API_KEY, LLM_MODEL, FALLBACK_MODEL

uvicorn llm_gateway.main:app --reload --port 3000
```

Or run with Docker:

```bash
docker build -t llm-gateway .
docker run --rm -p 3000:3000 --env-file .env llm-gateway
```

```bash
curl -sS -X POST http://127.0.0.1:3000/v1/chat \
  -H "Content-Type: application/json" \
  -H "X-Route-Policy: router" \
  -d '{"messages":[{"role":"user","content":"What is HTTP 200?"}],"temperature":0}'
```

### Environment Variables

| Variable | Default | Description |
| --- | --- | --- |
| `LLM_BASE_URL` | `[https://api.openai.com/v1](https://api.openai.com/v1)` | OpenAI-compatible base URL |
| `LLM_API_KEY` | `""` | Bearer token for upstream requests |
| `LLM_MODEL` | `gemini-3.5-flash-lite` (Gemini URL) | Model mapped to `cheap-model` / alternate fallback |
| `FALLBACK_MODEL` | `""` (`gemini-3-flash-preview` on Gemini URL) | Fallback target and `strong-model` alias on Gemini URLs |
| `LLM_GATEWAY_DB_PATH` | `llm_gateway.db` | SQLite database file path |

---

## API Reference

### `POST /v1/chat`

- **Query:** `?no_cache=false` (set `true` to bypass cache lookup and write).
- **Headers:** `X-Route-Policy` (`router` \| `always_cheap` \| `always_strong`, `400` if invalid) · `X-Bypass-Cache` (`1`, `true`, `yes`).
- **Status codes:** `200` (success / cache hit / fallback) · `400` (invalid policy) · `422` (validation error) · `502` (primary and fallback failed).
- **Logged `route_reason` values:** `has_code`, `hard_keyword`, `long_context`, `simple_short`, `policy_always_cheap`, `policy_always_strong`, `primary_failed_fallback`, `cache`.

```json
// Request
{
  "messages": [{ "role": "user", "content": "Explain why HTTP 429 uses exponential backoff." }],
  "temperature": 0
}

// Response (200 OK)
{
  "answer": "...",
  "model_used": "gemini-3.5-flash-lite",
  "cost": 0.000142
}
```

---

## Testing & Evaluation

```bash
pytest -v                               # 50 unit & integration tests
python eval.py --delay 3.0              # benchmark all 3 policies sequentially
python eval.py --policy router --delay 3.0
python plot_results.py                  # regenerate results.png from eval_*.json
```

---

## Known Limitations

- **Single-process cache:** `RESPONSE_CACHE` is an unbounded in-memory `dict` (no TTL, eviction, persistence, or semantic matching); fallback answers are stored under the primary logical model key.
- **Multi-turn routing & heuristics:** `agent.py` appends tool outputs as `role="user"`, so `hard_keyword` tasks drop back to `cheap-model` on turn 2+. Code indicators are case-sensitive substrings, keywords lack word boundaries, and `long_context` counts characters rather than tokens. None of the 20 tasks in `tasks.json` trigger `has_code` or `> 2000` characters.
- **Latency & I/O defaults:** `30.0s` timeout applies per attempt (worst-case `158.5s`, no circuit breaker, `Retry-After` parsing, or overall deadline). Creates a new `httpx.AsyncClient` per request and runs sync `sqlite3` writes inside `async def chat()` without WAL mode.
- **Provider coupling & scope:** Model aliasing only maps when `generativelanguage.googleapis.com` is in `LLM_BASE_URL`, and `pricing.py` uses static tables (`ValueError` on unlisted models). Omits inbound auth/rate limiting, SSE streaming, PII/injection guards, output schema checks, and exponent bounds in `calculator()`. Non-retryable `4xx`, `ConnectError`, no-fallback exhaustion, and pricing `ValueError` skip `request_logs`; `eval.py` reads `id > start_log_id` (sequential single-tenant only).
