# llm-gateway (route-wise)

A minimal FastAPI + httpx + SQLite LLM gateway with rule-based model routing, exponential-backoff retries, fallback handling, response caching, a framework-free tool-using agent loop, and an evaluation harness.

## Results

> **Pending live evaluation:** Real benchmark numbers have not been generated yet because `.env` still contains placeholder credentials (`LLM_API_KEY=your-api-key`). Once configured, run `python eval.py` and `python plot_results.py` to replace this placeholder with measured results:  
> _Router was **[PENDING: X]%** cheaper than `always_strong` with **[PENDING: Y]** percentage points lower pass rate across the 20 tasks in `tasks.json`._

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
uvicorn llm_gateway.main:app --reload
```

### 3. Run the Evaluation Suite (Sequential Policies)

```bash
python eval.py
```

This runs `always_cheap`, `always_strong`, and `router` sequentially (to avoid rate limits) with `temperature=0` and `X-Bypass-Cache: true`, prints per-policy metrics, and writes `eval_always_cheap.json`, `eval_always_strong.json`, and `eval_router.json`.

### 4. Plot Results

```bash
python plot_results.py
```

Reads the three evaluation JSON files and saves the `cost` vs. `pass_rate` scatter plot to `results.png`.

### 5. Run Unit & Integration Tests

```bash
pytest -v
```
