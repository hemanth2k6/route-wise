# route-wise (`llm-gateway`)

A lightweight FastAPI gateway for OpenAI-compatible LLM APIs providing deterministic tier routing, bounded retries with model fallback, exact-match response caching, SQLite cost/latency telemetry, a framework-free tool-using agent loop, and a reproducible policy evaluation harness.

---

## Problem

Production LLM integrations hit four recurring engineering failure modes when clients call model providers directly:

- **Cost vs. capability mismatch:** Routing every request to a frontier model overpays for simple lookups and formatting tasks, while routing every request to a small model degrades reliability on code, reasoning, and long-context prompts.
- **Transient upstream failures:** Provider APIs return HTTP `429` rate limits, `5xx` errors, and request timeouts. Naive callers either fail immediately on transient faults or retry aggressively without backoff, jitter, or fallback models.
- **Duplicate inference spend:** Identical deterministic requests (`temperature=0`) re-execute upstream calls and bill full token cost when no request-level cache sits in front of the provider.
- **Zero centralized observability:** Without a single gateway boundary, teams lack consistent per-request attribution of model used, token volume, latency, status, routing rationale, and USD spend—and provider swaps leak across every caller.

---

## Project Statement

**`route-wise`** (`llm-gateway`) places a single, OpenAI-compatible HTTP service (`POST /v1/chat`) between clients (or agents) and upstream LLM providers. It decouples application code from specific vendor model names, assigns requests to a low-cost or high-capability tier using inspectable rules, caches exact deterministic responses in memory, isolates retries and fallback behavior in one tested layer, and logs structured cost and latency metadata to SQLite.

The repository also includes:

- A **framework-free tool-using agent loop** (`llm_gateway/agent.py`) that executes directly against the gateway ASGI app using `httpx.ASGITransport` with a safe `ast`-based calculator and local lookup tool.
- A **multi-policy evaluation harness** (`eval.py`, `tasks.json`, `plot_results.py`) that benchmarks `always_cheap`, `always_strong`, and `router` sequentially against identical tasks with caching disabled.

The codebase intentionally avoids heavy orchestration frameworks and external infrastructure dependencies so every routing rule, retry branch, fallback path, and cost calculation stays small, auditable, and testable.

---

## Engineering Highlights & Measured Impact

Each bullet maps a concrete problem to the implemented mechanism and verifiable outcome:

- **Cut spend vs. uniform strong-model routing with zero classifier latency:** Deterministic rule routing (`has_code`, `hard_keyword`, `long_context`, `simple_short`) operates in sub-millisecond string/length checks with no auxiliary LLM call or extra API cost. In the committed 20-task evaluation (`eval_*.json`), `router` matched **`20/20` (`100.00%`)** pass rate and **`1.00` avg step score** at **`$0.003644` total cost** (`$0.000182/task`)—**`26.5%` lower cost than `always_strong`** (`$0.004957`, `$0.000248/task`), keeping **`49/54` (`90.7%`)** calls on the lower-cost model (`gemini-3.1-flash-lite`) and escalating **`4/54` (`7.4%`)** hard-keyword turns to `gemini-3.5-flash-lite`.
- **Reported the honest baseline against `always_cheap`:** On this arithmetic and lookup benchmark, `always_cheap` also achieved **`20/20` (`100.00%`)** (`$0.003579`), making `router` **`1.8%` more expensive than `always_cheap`** with no accuracy gain on `tasks.json`. Routing delivers net savings over `always_strong` immediately, and outperforms `always_cheap` on quality only when workloads include tasks where the lower-cost model fails.
- **Recovered live from upstream failures without masking errors:** Outbound calls retry HTTP `429`, `5xx`, and timeouts up to 3 times (`4` total attempts) with exponential backoff plus uniform jitter (`1.0–1.5s`, `2.0–2.5s`, `4.0–4.5s`), fail fast on non-retryable `4xx` responses (e.g., `400`/`401`), and attempt a single fallback call to an alternate model before logging `failed` and returning HTTP `502`. In the recorded `router` run, fallback fired once (`status="fallback"`, `route_reason="primary_failed_fallback"`), recovering the task instead of aborting the evaluation.
- **Eliminated repeat deterministic inference calls with explicit eval isolation:** Exact-match SHA-256 caching applies strictly when `temperature == 0` and neither `?no_cache=true` nor `X-Bypass-Cache: true` is set, returning `model_used="cache"` and `$0.00` cost on hits. Both the evaluation harness and policy comparison tests bypass caching so benchmark numbers reflect true upstream execution and token cost.
- **Attributed real token spend and routing decisions per request:** Cost is calculated from the *actual* model that fulfilled each request (including fallback transitions) using token counts returned by the provider, and persisted to SQLite (`request_logs`) alongside `latency_ms`, `status`, and `route_reason`—giving complete auditability across normal, fallback, cache-hit, and exhausted-fallback requests.
- **Removed unsafe execution and framework lock-in from tool calling:** The agent loop caps turns (`MAX_ITERATIONS = 6`), enforces JSON object parsing, invokes `POST /v1/chat` in-process via `httpx.ASGITransport` (exercising the real routing/caching/logging path without a network socket), and evaluates math expressions through a restricted `ast` whitelist rather than Python's `eval()`.
- **Verified core gateway behavior with automated CI:** **50 unit and integration tests** (`pytest`) cover API validation, routing rule precedence, backoff retries, fail-fast `401` handling, fallback success and `502` failure logging, cache hit/bypass behavior, pricing error paths, safe `ast` evaluation, and eval scoring—run automatically via GitHub Actions on Python `3.12` on every push.

---

## Benchmark Results

Measured across all **20 tasks** in `tasks.json` (8 easy, 8 medium, 4 hard) with `temperature=0`, caching bypassed (`X-Bypass-Cache: true`), and sequential policy execution (`gemini-3.1-flash-lite` as `cheap-model`, `gemini-3.5-flash-lite` as `strong-model`/fallback). Summary metrics come directly from the committed `eval_*.json` artifacts:

| Policy | Passed | Pass Rate | Avg Tool Score | Avg Step Score | Total Cost (USD) | Cost / Task (USD) |
| --- | --- | --- | --- | --- | --- | --- |
| `always_cheap` | 20/20 | 100.00% | 1.00 | 1.00 | `$0.003579` | `$0.000179` |
| `router` | 20/20 | 100.00% | 0.95 | 1.00 | `$0.003644` | `$0.000182` |
| `always_strong` | 20/20 | 100.00% | 0.95 | 0.95 | `$0.004957` | `$0.000248` |

*Per-policy operational telemetry from the corresponding local SQLite `request_logs` run (55, 55, and 54 upstream calls respectively; `p50`/`p95` linearly interpolated):*

| Policy | Calls | Prompt / Completion Tokens | `p50` Latency | `p95` Latency | Max Latency | Route / Status Breakdown |
| --- | --- | --- | --- | --- | --- | --- |
| `always_cheap` | 55 | `8,845` / `912` | `1,131 ms` | `34,817 ms` | `65,101 ms` | 55 `policy_always_cheap` (`success`) |
| `router` | 54 | `8,621` / `898` | `1,474 ms` | `48,194 ms` | `130,302 ms` | 49 `simple_short`, 4 `hard_keyword`, 1 `primary_failed_fallback` (`fallback`) |
| `always_strong` | 55 | `8,848` / `921` | `1,208 ms` | `5,552 ms` | `6,519 ms` | 55 `policy_always_strong` (`success`) |

Key takeaways:

- **Cost vs. `always_strong`:** `router` reduced total cost by **`26.5%`** while matching the `20/20` answer pass rate and achieving a higher average step score (`1.00` vs. `0.95`).
- **Cost vs. `always_cheap`:** `router` cost **`1.8%` more** on this workload because `always_cheap` already solved all 20 tasks and the `router` run incurred 4 strong-tier calls plus 1 fallback call (`gemini-3.5-flash-lite` pricing is `$0.30/$2.50` vs. `$0.25/$1.50` per 1M tokens for `gemini-3.1-flash-lite`).
- **Tail latency signal:** `always_cheap` and `router` show elevated `p95`/`max` latency due to upstream `429`/timeout retries on the primary model—including one `130.3s` recovered fallback in `router` (see [Known Limitations & Scope Boundaries](#known-limitations--scope-boundaries)).

![Policy Cost vs Pass Rate](results.png)

---

## Technology Stack

| Layer | Technology | Role in Repository | Rationale |
| --- | --- | --- | --- |
| Language & Runtime | Python `3.10+` (`3.12-slim` in Docker & CI) | Core gateway, agent, eval, and tests | Minimal boilerplate and strong async HTTP/testing ecosystem |
| API Framework | FastAPI (`>=0.110.0`) + Uvicorn (`>=0.29.0`) | Serves `POST /v1/chat`, header/query parsing, OpenAPI schema, lifespan DB init | Async request handling with tight Pydantic integration |
| Data Validation | Pydantic v2 (`>=2.0.0`) | Validates `ChatRequest` and `ChatResponse` contracts | Enforces non-empty messages and `0.0 <= temperature <= 2.0` at the HTTP edge |
| HTTP Client | `httpx` (`>=0.27.0`) | Async upstream `/chat/completions` calls, in-process agent transport, test mocking | Single library for outbound I/O, `ASGITransport`, and `MockTransport` |
| Persistence & Telemetry | SQLite (Python stdlib `sqlite3`) | Stores `request_logs` (model, tokens, latency, cost, status, route reason) | Zero external database setup for local and single-node operation |
| Caching & Safety | `hashlib` (SHA-256), `ast`, `operator` (stdlib) | Exact-match response cache keys and safe arithmetic evaluation | Avoids extra dependencies and eliminates `eval()` execution risk |
| Configuration | `python-dotenv` (`>=1.0.0`) | Loads provider URL, API key, and model settings from `.env` | Clean separation of local secrets from code |
| Evaluation & Visualization | `eval.py`, `matplotlib` (`>=3.8.0`) | Sequential multi-policy scoring and `results.png` scatter plot | Reproducible cost-vs-accuracy comparison across policies |
| Testing, CI & Packaging | `pytest` (`>=8.0.0`), GitHub Actions, Docker | 50 unit/integration tests on push and containerized runtime on port `3000` | Automated regression checks and portable deployment artifact |

---

## System Design

### Architecture

```text
+-----------------------+       POST /v1/chat         +----------------------------+
|   Client / Agent      | --------------------------> |      FastAPI Gateway       |
|  (agent.py loop via   |  Query: ?no_cache=false     |    llm_gateway/main.py     |
|   ASGITransport)      |  Headers:                   |  Pydantic: ChatRequest     |
|  - calculator() (AST) |    X-Route-Policy           +-------------+--------------+
|  - lookup() (local)   |    X-Bypass-Cache                         |
+-----------------------+                                           v
                                                      +----------------------------+
                                                      |   Policy & Rule Router     |
                                                      |   llm_gateway/router.py    |
                                                      |  1. has_code     -> strong |
                                                      |  2. hard_keyword -> strong |
                                                      |  3. >2000 chars  -> strong |
                                                      |  4. default      -> cheap  |
                                                      +-------------+--------------+
                                                                    |
                                         +--------------------------+--------------------------+
                                         | cache hit (temp==0 & not bypassed)                  | miss / uncacheable
                                         v                                                     v
                          +----------------------------+                        +----------------------------+
                          |  In-Memory SHA-256 Cache   |                        |   call_provider (httpx)    |
                          |  RESPONSE_CACHE            |                        |  - Map Gemini model aliases|
                          |  model="cache", cost=0.0   |                        |  - 3 retries (1/2/4s + jit)|
                          +--------------+-------------+                        |  - 4xx fail fast           |
                                         |                                      |  - Single fallback attempt |
                                         |                                      |  - Both fail -> HTTP 502   |
                                         |                                      +--------------+-------------+
                                         |                                                     |
                                         +--------------------------+--------------------------+
                                                                    v
                                                      +----------------------------+
                                                      |  Pricing & SQLite Logger   |
                                                      |  pricing.py + db.py        |
                                                      |  request_logs table        |
                                                      +----------------------------+
```

### Request Lifecycle

1. **Startup initialization:** FastAPI `lifespan()` calls `init_db()` so the `request_logs` table exists before traffic arrives.
2. **Validation:** `ChatRequest` rejects empty `messages`, empty `role`, or out-of-range `temperature` with HTTP `422`.
3. **Policy and route selection:** `X-Route-Policy` selects `router` (default), `always_cheap`, or `always_strong`; unknown values return HTTP `400`. Under `router`, `route()` evaluates rules in strict precedence order:
   - `has_code`: case-sensitive match in the last `user` message for `("def ", "function ", "class ", "import ", "```")` → `strong-model`.
   - `hard_keyword`: case-insensitive substring match in the last `user` message for `("analyze", "prove", "step by step", "derive", "explain why")` → `strong-model`.
   - `long_context`: total character length across all messages `> 2000` → `strong-model`.
   - `simple_short`: default fallback → `cheap-model`.
4. **Exact-match cache gate:** When `temperature == 0` and neither `?no_cache=true` nor `X-Bypass-Cache` (`"1"`, `"true"`, `"yes"`) is set, `make_cache_key()` hashes the logical model, serialized messages, and temperature with SHA-256. Hits log `status="cache_hit"`, `route_reason="cache"`, `cost=0.0`, and return immediately.
5. **Upstream execution, retries, and fallback:** `call_provider()` sends an OpenAI-compatible `POST {LLM_BASE_URL}/chat/completions` payload with a `30.0s` per-attempt timeout.
   - HTTP `429`, HTTP `500–599`, and `httpx.TimeoutException` retry up to `3` times (`4` attempts total) with backoff `(2 ** (attempt - 1)) + random.uniform(0, 0.5)`.
   - Non-retryable `4xx` errors (such as `400`/`401`/`403`/`404`) raise immediately with no retries and no fallback.
   - When retries exhaust on a retryable error or timeout and `FALLBACK_MODEL` is configured, the gateway makes one non-retried call to the fallback model. On Gemini base URLs where the resolved primary model equals `FALLBACK_MODEL`, the fallback target flips to `LLM_MODEL`, allowing degraded strong-model calls to fall back cleanly to the cheap model.
   - If the fallback call raises `httpx.HTTPError`, the gateway logs `status="failed"` with `cost=0.0` and returns HTTP `502`.
6. **Cost calculation, caching, and logging:** `calculate_cost()` computes USD spend from the *actual* serving model's token rates in `llm_gateway/pricing.py`. Cacheable responses populate `RESPONSE_CACHE`, one row is written to `request_logs`, and `ChatResponse` returns `{answer, model_used, cost}`.

### Key Design Decisions

- **Deterministic rules over a classifier model:** Eliminates extra token spend, network hops, and circular failures when upstream providers are rate-limited, while recording an explicit `route_reason` on every request for debugging.
- **Logical model aliases decoupled from provider IDs:** Routing returns `cheap-model` and `strong-model`, keeping rule logic independent from vendor model names (`_resolve_provider_model()` handles provider mapping at the HTTP boundary).
- **Bidirectional fallback safety:** Avoiding self-fallback (`primary == fallback`) ensures that a failing `strong-model` call fails over to `LLM_MODEL` rather than repeating the same exhausted endpoint.
- **Jittered exponential backoff with fail-fast `4xx`:** Random jitter mitigates synchronized retry spikes during `429`/`503` incidents, while failing fast on client/auth errors avoids wasting quota and latency on requests that cannot succeed.
- **Temperature-gated caching & `X-Bypass-Cache`:** Restricting caching to `temperature == 0` avoids freezing sampled responses, and header-based bypass lets `eval.py` measure uncached accuracy and spend without changing server config.
- **In-process agent transport (`ASGITransport`):** Running `agent.py` directly against the FastAPI ASGI app guarantees the agent exercises identical routing, caching, cost tracking, and logging logic as external HTTP callers.

### Known Limitations & Scope Boundaries

Documented explicitly so behavior and operational tradeoffs are clear:

- **Exact-match, single-process cache:** `RESPONSE_CACHE` is an in-memory Python `dict` without TTL, eviction, persistence, or cross-replica sharing—not a semantic/embedding cache. Keys concatenate `model + str(messages) + str(temperature)` (order-sensitive, no delimiter) using the logical model name, and fallback answers are stored under the primary model's key.
- **Multi-turn router interaction:** `agent.py` appends tool outputs with `role="user"`. Because `router.py` inspects only the last `user` message for code markers and hard keywords, a `hard_keyword` task routes to `strong-model` on turn 1 and reverts to `cheap-model` on turn 2+.
- **Heuristic rule boundaries:** `CODE_INDICATORS` is case-sensitive and substring-based; `HARD_KEYWORDS` lacks word boundaries; context length counts characters rather than tokens. None of the 20 tasks in `tasks.json` trigger `has_code` or exceed `2000` characters.
- **Per-attempt timeout ceiling:** `DEFAULT_TIMEOUT = 30.0s` applies per attempt rather than across the full request lifecycle, yielding a worst-case latency of `158.5s` (`4 × 30s + 8.5s max backoff + 30s fallback`, reflected in the `130.3s` fallback row above). No circuit breaker, `Retry-After` parsing, or overall request deadline is implemented.
- **Single-node I/O defaults:** `call_provider()` constructs an `httpx.AsyncClient` per request (no connection pooling), and `log_request()` performs synchronous `sqlite3` writes inside `async def chat()` without WAL mode or connection pooling.
- **Gemini-specific model aliasing & hardcoded pricing:** `_resolve_provider_model()` currently maps `cheap-model`/`strong-model` only when `"generativelanguage.googleapis.com"` appears in `LLM_BASE_URL`, and `pricing.py` uses static USD-per-1M-token tables that raise `ValueError` for unlisted model IDs.
- **Non-production security surface:** The gateway does not implement inbound authentication, inbound rate limiting, streaming (`SSE`), PII redaction, prompt-injection/jailbreak detection, output JSON-schema validation, or exponent bounds on `calculator()`'s `**` operator.
- **Unlogged edge failures & packaging:** Non-retryable `4xx` errors, `httpx.ConnectError`, retry exhaustion without `FALLBACK_MODEL`, and unknown-model `ValueError` propagate without writing a `request_logs` row. `eval.py` sums cost across `request_logs.id > start_log_id` without run-ID isolation (safe only for sequential single-tenant evals). `matplotlib` is included in runtime `requirements.txt` and `Dockerfile`.

---

## API Reference

### `POST /v1/chat`

**Query Parameters**

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `no_cache` | `bool` | `false` | Skip cache lookup and write for this request |

**Optional Headers**

| Header | Values | Description |
| --- | --- | --- |
| `X-Route-Policy` | `router` (default), `always_cheap`, `always_strong` | Override routing policy; invalid values return HTTP `400` |
| `X-Bypass-Cache` | `1`, `true`, `yes` (case-insensitive) | Skip cache lookup and write for this request |

**Request Body**

```json
{
  "messages": [
    { "role": "user", "content": "Explain why HTTP 429 uses exponential backoff." }
  ],
  "temperature": 0
}
```

**Response Body (`200 OK`)**

```json
{
  "answer": "...",
  "model_used": "gemini-3.5-flash-lite",
  "cost": 0.000142
}
```

**Status Codes:** `200` (success / cache hit / recovered fallback), `400` (invalid `X-Route-Policy`), `422` (Pydantic validation failure), `502` (primary and fallback models failed).

**Logged `route_reason` Values:** `has_code`, `hard_keyword`, `long_context`, `simple_short`, `policy_always_cheap`, `policy_always_strong`, `primary_failed_fallback`, `cache`.

---

## Configuration & Local Development

### Environment Variables

| Variable | Default | Description |
| --- | --- | --- |
| `LLM_BASE_URL` | `https://api.openai.com/v1` | OpenAI-compatible API base URL (e.g., Gemini OpenAI endpoint in `.env.example`) |
| `LLM_API_KEY` | `""` | Bearer token sent in the `Authorization` header |
| `LLM_MODEL` | `gemini-3.5-flash-lite` (on Gemini URL) | Provider model mapped to `cheap-model` (and alternate fallback) |
| `FALLBACK_MODEL` | `""` (`gemini-3-flash-preview` on Gemini URL) | Fallback model and `strong-model` alias on Gemini URLs |
| `LLM_GATEWAY_DB_PATH` | `llm_gateway.db` | Path to the SQLite database file |

### Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
# Populate LLM_BASE_URL, LLM_API_KEY, LLM_MODEL, and FALLBACK_MODEL in .env
```

### Run the Gateway

```bash
uvicorn llm_gateway.main:app --reload --port 3000
```

Or run via Docker:

```bash
docker build -t llm-gateway .
docker run --rm -p 3000:3000 --env-file .env llm-gateway
```

### Example Request

```bash
curl -sS -X POST http://127.0.0.1:3000/v1/chat \
  -H "Content-Type: application/json" \
  -H "X-Route-Policy: router" \
  -d '{"messages":[{"role":"user","content":"What is HTTP 200?"}],"temperature":0}'
```

### Run Tests, Evaluation, and Plotting

```bash
# Run the 50-test unit and integration suite
pytest -v

# Evaluate always_cheap, always_strong, and router sequentially (--delay defaults to 3.0s)
python eval.py --delay 3.0

# Evaluate a single policy
python eval.py --policy router --delay 3.0

# Regenerate the cost vs. pass-rate scatter plot from eval_*.json
python plot_results.py
```

---

## Repository Structure

```text
.
├── llm_gateway/
│   ├── main.py          # FastAPI app, /v1/chat, cache, retries, Gemini alias & fallback
│   ├── router.py        # Ordered rule-based tier router (has_code/hard_keyword/long_context)
│   ├── pricing.py       # Per-1M-token pricing tables and calculate_cost()
│   ├── models.py        # Pydantic request/response schemas
│   ├── db.py            # SQLite schema initialization and request_logs writer
│   └── agent.py         # Framework-free tool loop (AST calculator + local lookup)
├── tests/               # 50 pytest unit and integration tests (7 modules)
├── eval.py              # Sequential multi-policy evaluation harness
├── plot_results.py      # Generates results.png from eval_*.json
├── tasks.json           # 20 evaluation tasks (8 easy, 8 medium, 4 hard)
├── eval_*.json          # Committed benchmark summaries per policy
├── results.png          # Cost vs. pass-rate scatter plot
├── Dockerfile           # python:3.12-slim container exposing port 3000
├── .github/workflows/   # CI workflow running pytest -v on push
├── .env.example         # Example OpenAI-compatible Gemini configuration
├── pyproject.toml       # Package metadata and dev dependencies
└── requirements.txt     # Runtime dependencies for container builds
```
