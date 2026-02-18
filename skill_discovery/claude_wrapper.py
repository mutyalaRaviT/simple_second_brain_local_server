"""
Claude API wrapper — sonnet_thinking(prompt).

All agent interactions go through this single wrapper.
Currently returns mock/canned responses for the requirements phase.
Swap the mock handler for a live API client when ready.

Usage:
    response = await claude_sonnet(thinking=True, plan=False, prompt=sexpr_tree)
    # or the convenience alias:
    response = await sonnet_thinking(prompt_sexpr)
"""

from __future__ import annotations

import asyncio
import uuid
from enum import Enum
from typing import Callable

from skill_discovery.sexpr import SExpr, Symbol, serialize, make_response_envelope


# ---------------------------------------------------------------------------
# Thinking modes
# ---------------------------------------------------------------------------

class ThinkingMode(Enum):
    NO_THINK = ("no-think", False, False)
    STANDARD_THINK = ("standard-think", True, False)
    DEEP_THINK = ("deep-think", True, True)

    def __init__(self, label: str, thinking: bool, plan: bool):
        self.label = label
        self.thinking = thinking
        self.plan = plan


# ---------------------------------------------------------------------------
# Mock handler registry — one mock per agent role
# ---------------------------------------------------------------------------

_mock_handlers: dict[str, Callable] = {}


def register_mock(agent_role: str):
    """Decorator to register a mock response handler for an agent role."""
    def decorator(fn: Callable):
        _mock_handlers[agent_role] = fn
        return fn
    return decorator


# ---------------------------------------------------------------------------
# Core wrapper
# ---------------------------------------------------------------------------

async def claude_sonnet(
    thinking: bool,
    plan: bool,
    prompt: SExpr,
) -> SExpr:
    """
    Send a prompt-envelope to Claude Sonnet with thinking mode.

    Contract:
        (claude_sonnet
          (thinking <bool>)
          (plan <bool>)
          (prompt <prompt-envelope>))

    In mock mode (current): dispatches to registered mock handlers.
    In live mode (future):  sends to Claude API via httpx.

    Returns a (response-envelope ...) S-expression.
    """
    # Extract agent role from the prompt envelope
    agent_node = prompt.find("agent")
    agent_role = "unknown"
    if agent_node and agent_node.children:
        child = agent_node.children[0]
        agent_role = child.name if isinstance(child, Symbol) else str(child)

    # Extract prompt ID
    id_node = prompt.find("id")
    prompt_id = ""
    if id_node and id_node.children:
        prompt_id = str(id_node.children[0])

    # Dispatch to mock handler
    handler = _mock_handlers.get(agent_role)
    if handler is None:
        return _default_mock_response(prompt_id, agent_role)

    result = handler(prompt, thinking, plan)
    if asyncio.iscoroutine(result):
        result = await result
    return result


async def sonnet_thinking(prompt: SExpr) -> SExpr:
    """
    Convenience alias: claude_sonnet(thinking=True, plan=False, prompt=prompt).

    This is the primary entry point agents use.
    """
    return await claude_sonnet(thinking=True, plan=False, prompt=prompt)


async def sonnet_deep(prompt: SExpr) -> SExpr:
    """Deep thinking mode: thinking=True, plan=True."""
    return await claude_sonnet(thinking=True, plan=True, prompt=prompt)


async def sonnet_fast(prompt: SExpr) -> SExpr:
    """No thinking mode: thinking=False, plan=False."""
    return await claude_sonnet(thinking=False, plan=False, prompt=prompt)


async def run_thinking_sweep(prompt: SExpr) -> dict[str, SExpr]:
    """
    Run the same prompt at all three thinking levels.

    Returns:
        {
            "no-think": response_envelope,
            "standard-think": response_envelope,
            "deep-think": response_envelope,
        }

    Used to build the convergence-by-depth map.
    """
    results = await asyncio.gather(
        sonnet_fast(prompt),
        sonnet_thinking(prompt),
        sonnet_deep(prompt),
    )
    return {
        ThinkingMode.NO_THINK.label: results[0],
        ThinkingMode.STANDARD_THINK.label: results[1],
        ThinkingMode.DEEP_THINK.label: results[2],
    }


# ---------------------------------------------------------------------------
# Default mock (fallback)
# ---------------------------------------------------------------------------

def _default_mock_response(prompt_id: str, agent_role: str) -> SExpr:
    """Generic mock response for unregistered agents."""
    return make_response_envelope(
        prompt_id=prompt_id,
        agent=agent_role,
        status="ok",
        payload=SExpr("mock-payload", [
            SExpr("note", ["No mock handler registered for this agent role"]),
        ]),
        confidence=0.5,
        trace=SExpr("trace", [
            SExpr("mock", [True]),
        ]),
    )


# ---------------------------------------------------------------------------
# Future: live API client (placeholder)
# ---------------------------------------------------------------------------

# When ready to go live, replace the mock dispatch in claude_sonnet() with:
#
#   async with httpx.AsyncClient() as client:
#       response = await client.post(
#           "https://api.anthropic.com/v1/messages",
#           headers={...},
#           json={
#               "model": "claude-sonnet-4-5-20250929",
#               "max_tokens": 8192,
#               "thinking": {"type": "enabled", "budget_tokens": 4096} if thinking else None,
#               "messages": [{"role": "user", "content": serialize(prompt)}],
#           },
#       )
#       return parse(response.json()["content"][0]["text"])
