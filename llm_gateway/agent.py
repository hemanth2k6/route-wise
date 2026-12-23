"""Minimal tool-using agent loop backed by the /v1/chat gateway endpoint."""

from __future__ import annotations

import ast
import json
import operator
from typing import Any

import httpx

from llm_gateway.db import init_db
from llm_gateway.main import app, get_db_path

MAX_ITERATIONS = 6

FACTS: dict[str, str] = {
    "python_creator": "Guido van Rossum created Python, first released in 1991.",
    "earth_radius_km": "6371",
    "speed_of_light_km_s": "299792",
    "water_boiling_c": "100",
    "http_ok_status": "200",
    "gateway_cheap_model": "cheap-model",
    "gateway_strong_model": "strong-model",
}

SYSTEM_PROMPT = (
    "You are a helpful assistant with two tools:\n"
    "1. calculator(expression): evaluates basic arithmetic math expressions.\n"
    "2. lookup(key): looks up a fact by key.\n\n"
    "Respond ONLY with valid JSON in one of these exact formats:\n"
    '{"tool": "calculator", "args": "<expression>"}\n'
    '{"tool": "lookup", "args": "<key>"}\n'
    '{"final_answer": "<exact concise value or name, no extra words or units>"}'
)

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _eval_math_node(node: ast.AST) -> int | float:
    if isinstance(node, ast.Expression):
        return _eval_math_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left = _eval_math_node(node.left)
        right = _eval_math_node(node.right)
        return _BIN_OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_math_node(node.operand))
    raise ValueError(f"Unsupported expression element: {type(node).__name__}")


def calculator(expression: str) -> str:
    """Safely evaluate a basic arithmetic expression."""
    try:
        tree = ast.parse(expression.strip(), mode="eval")
        result = _eval_math_node(tree)
        return str(result)
    except Exception as exc:
        return f"Error: {exc}"


def lookup(key: str) -> str:
    """Look up a fact by key in the local facts dictionary."""
    normalized = key.strip().lower()
    if normalized in FACTS:
        return FACTS[normalized]
    return f"No fact found for '{key}'."


TOOLS = {
    "calculator": calculator,
    "lookup": lookup,
}


def _parse_agent_json(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError("Agent response JSON must be an object")
    return parsed


async def _call_gateway(
    client: httpx.AsyncClient,
    messages: list[dict[str, str]],
    *,
    policy: str = "router",
    bypass_cache: bool = False,
) -> str:
    headers: dict[str, str] = {"X-Route-Policy": policy}
    if bypass_cache:
        headers["X-Bypass-Cache"] = "true"
    response = await client.post(
        "/v1/chat",
        headers=headers,
        json={"messages": messages, "temperature": 0},
    )
    response.raise_for_status()
    return response.json()["answer"]


async def run_agent(
    query: str,
    *,
    max_iterations: int = MAX_ITERATIONS,
    policy: str = "router",
    bypass_cache: bool = False,
) -> dict[str, Any]:
    """Run the minimal tool-calling agent loop through the /v1/chat gateway."""
    init_db(get_db_path())

    messages: list[dict[str, str]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": query},
    ]
    tools_called: list[str] = []

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://gateway",
    ) as client:
        for _ in range(max_iterations):
            raw_reply = await _call_gateway(
                client,
                messages,
                policy=policy,
                bypass_cache=bypass_cache,
            )
            try:
                parsed = _parse_agent_json(raw_reply)
            except (json.JSONDecodeError, ValueError) as exc:
                return {
                    "final_answer": None,
                    "error": f"Invalid JSON response from model: {exc}",
                    "tools_called": tools_called,
                    "success": False,
                }

            if "final_answer" in parsed:
                return {
                    "final_answer": str(parsed["final_answer"]),
                    "tools_called": tools_called,
                    "success": True,
                }

            tool_name = parsed.get("tool")
            tool_args = str(parsed.get("args", ""))
            tools_called.append(str(tool_name))

            if tool_name in TOOLS:
                tool_output = TOOLS[tool_name](tool_args)
            else:
                tool_output = f"Error: unknown tool '{tool_name}'"

            messages.append({"role": "assistant", "content": raw_reply})
            messages.append(
                {
                    "role": "user",
                    "content": f"Tool '{tool_name}' result: {tool_output}",
                }
            )

    return {
        "final_answer": None,
        "error": f"Max iterations ({max_iterations}) exceeded",
        "tools_called": tools_called,
        "success": False,
    }
