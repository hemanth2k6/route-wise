# llm-gateway

FastAPI + httpx + SQLite (`sqlite3` standard library) gateway foundation.

## Structure

- `llm_gateway/db.py`: SQLite schema (`request_logs`) and connection/initialization helpers.
- `llm_gateway/models.py`: Pydantic request/response models for `/v1/chat` (`ChatMessage`, `ChatRequest`, `ChatResponse`).
- `llm_gateway/pricing.py`: Model `PRICE_TABLE` and `calculate_cost` helper.
- `llm_gateway/main.py`: FastAPI application shell (endpoint logic not yet implemented).

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Run tests

```bash
python3 -m unittest discover -s tests -v
```
