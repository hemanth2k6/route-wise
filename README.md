# llm-gateway (route-wise)

A minimal FastAPI + httpx + SQLite LLM gateway with rule-based model routing, exponential-backoff retries, fallback handling, response caching, a framework-free tool-using agent loop, and an evaluation harness.

## Results

Measured across all 20 tasks in `tasks.json` using the Gemini free-tier models (`gemini-3.5-flash-lite` as cheap, `gemini-3-flash-preview` as strong/fallback, `temperature=0`, caching bypassed, `4.0s` delay between tasks):

- **Summary:** `router` was **31.6% cheaper than `always_cheap`** (`$0.003391` vs. `$0.004957`) with **20 percentage points lower pass rate** (`80.00%` vs. `100.00%`), while outperforming `always_strong` (`45.00%` pass rate, `$0.002503` total cost) because `gemini-3-flash-preview` hit its free-tier daily quota after 9 tasks in `always_strong` and again on the 4 hard tasks routed to it under `router` (`16/16` passed on `simple_short` tasks).

| Policy | Passed | Pass Rate | Avg Tool Score | Avg Step Score | Total Cost (USD) |
| --- | --- | --- | --- | --- | --- |
| `always_cheap` | 20/20 | 100.00% | 0.95 | 0.95 | `$0.004957` |
| `always_strong` | 9/20 | 45.00% | 0.45 | 1.00 | `$0.002503` |
| `router` | 16/20 | 80.00% | 0.80 | 0.95 | `$0.003391` |

![Policy Cost vs Pass Rate](results.png)

## Architecture

```text
+-------------------+       POST /v1/chat        +---------------------------+
|   Client / Agent  | -------------------------> |       FastAPI Gateway     |
|  (agent.py loop)  |  headers:                  |     llm_gateway/main.py   |
|  - calculator()   |   X-Route-Policy           +-------------+-------------+
|  - lookup()       |   X-Bypass-Cache                         |
+-------------------+                                          v
                                                 +---------------------------+
                                                 |  Policy / Rule Router     |
                                                 |  llm_gateway/router.py    |
                                                 |  1. code -> strong        |
                                                 |  2. hard kw -> strong     |
                                                 |  3. >2000 chars -> strong |
                                                 |  4. else -> cheap         |
                                                 +-------------+-------------+
                                                               |
                                     +-------------------------+-------------------------+
                                     | cache hit (temp==0 & not bypassed)                | cache miss
                                     v                                                   v
                        +-------------------------+                         +-------------------------+
                        |  In-Memory SHA-256 Dict |                         |  call_provider (httpx)  |
                        |  RESPONSE_CACHE         |                         |  - 3 retries (1/2/4s)   |
                        |  model="cache", cost=0  |                         |  - 400/401 fail fast    |
                        +------------+------------+                         |  - FALLBACK_MODEL once  |
                                     |                                      +------------+------------+
                                     |                                                   |
                                     +-------------------------+-------------------------+
                                                               v
                                                 +---------------------------+
                                                 |   SQLite (sqlite3 stdlib) |
                                                 |   request_logs table      |
                                                 |   cost, tokens, status    |
                                                 +---------------------------+
```

## Design Decisions

- **Why a rules-based router:** Deterministic string/length rules add sub-millisecond overhead, require no extra classifier LLM call or API cost, avoid circular failures when upstream models are degraded, and record an explicit, auditable `route_reason` (`has_code`, `hard_keyword`, `long_context`, `simple_short`) on every request.
- **Why `temperature=0` in evals:** Greedy/near-deterministic decoding reduces run-to-run variance across policies and makes structured JSON tool-call outputs (`{"tool": ..., "args": ...}` / `{"final_answer": ...}`) more consistent so differences reflect model capability rather than sampling noise.
- **Why caching is disabled during evals:** Evaluation compares true accuracy and real inference cost across `always_cheap`, `always_strong`, and `router`. Skipping cache lookup and cache writes via `X-Bypass-Cache: true` prevents cached answers from zeroing out costs or bypassing model execution on repeated prompts.

## How to Run

### 1. Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
# Edit .env with your real LLM_BASE_URL, LLM_API_KEY, LLM_MODEL, and FALLBACK_MODEL
```

### 2. Start the Gateway Server

```bash
uvicorn llm_gateway.main:app --reload --port 3000
```

Or via Docker:

```bash
docker build -t llm-gateway .
docker run --rm -p 3000:3000 --env-file .env llm-gateway
```

### 3. Run the Evaluation Suite (Sequential Policies)

```bash
python eval.py --delay 4.0
```

This runs `always_cheap`, `always_strong`, and `router` sequentially (with a pause between tasks for free-tier rate limits), forces `temperature=0` and `X-Bypass-Cache: true`, prints per-policy metrics, and writes `eval_always_cheap.json`, `eval_always_strong.json`, and `eval_router.json`.

### 4. Plot Results

```bash
python plot_results.py
```

Reads the three evaluation JSON files and saves the `cost` vs. `pass_rate` scatter plot to `results.png`.

### 5. Run Unit & Integration Tests

```bash
pytest -v
```
