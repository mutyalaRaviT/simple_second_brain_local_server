"""
Agent: Opus-Planner (Track A — Planning)

Role: Given a task category, produce a skill plan — what skills matter,
why, and in what combinations.

Runs: Once per task category. Expensive, infrequent.
"""

from __future__ import annotations

import uuid

from skill_discovery.sexpr import SExpr, Symbol, make_prompt_envelope, make_response_envelope
from skill_discovery.claude_wrapper import sonnet_thinking, register_mock


async def run_opus_planner(
    task_type: str,
    domain: str,
    max_skills: int = 12,
    must_include: list[str] | None = None,
    domain_knowledge: list[str] | None = None,
) -> SExpr:
    """
    Build and send the Opus-Planner prompt. Returns the response envelope.
    """
    must_include = must_include or []
    domain_knowledge = domain_knowledge or []

    constraints_children: list = [SExpr("max-skills", [max_skills])]
    if must_include:
        constraints_children.append(
            SExpr("must-include", [SExpr("skill", [Symbol(s)]) for s in must_include])
        )
    if domain_knowledge:
        constraints_children.append(
            SExpr("domain-knowledge", [Symbol(dk) for dk in domain_knowledge])
        )

    context = SExpr("context", [
        SExpr("task-type", [Symbol(task_type)]),
        SExpr("domain", [Symbol(domain)]),
        SExpr("constraints", constraints_children),
    ])

    instruction = SExpr("instruction", [
        SExpr("analyze-task-type", [
            SExpr("identify-required-skills"),
            SExpr("rank-by-criticality"),
            SExpr("define-execution-strategy"),
            SExpr("flag-skill-interactions", [
                SExpr("note", ["which skills amplify or cancel each other"]),
            ]),
        ]),
    ])

    output_spec = SExpr("output-spec", [
        SExpr("skill-plan", [
            SExpr("skills", [
                SExpr("skill*", [
                    SExpr("name", [Symbol("symbol")]),
                    SExpr("criticality", [Symbol("high|medium|low")]),
                    SExpr("reasoning", [Symbol("string")]),
                ]),
            ]),
            SExpr("interactions", [
                SExpr("pair*", [
                    SExpr("skill-a", [Symbol("symbol")]),
                    SExpr("skill-b", [Symbol("symbol")]),
                    SExpr("effect", [Symbol("amplify|cancel|neutral")]),
                ]),
            ]),
            SExpr("execution-strategy", [Symbol("sexpr")]),
        ]),
    ])

    envelope = make_prompt_envelope(
        agent="opus-planner",
        phase="planning",
        thinking=True,
        plan=False,
        context=context,
        instruction=instruction,
        output_spec=output_spec,
    )

    return await sonnet_thinking(envelope)


# ---------------------------------------------------------------------------
# Mock handler
# ---------------------------------------------------------------------------

@register_mock("opus-planner")
def mock_opus_planner(prompt: SExpr, thinking: bool, plan: bool) -> SExpr:
    """Return a canned Opus-Planner response."""
    id_node = prompt.find("id")
    prompt_id = str(id_node.children[0]) if id_node and id_node.children else "unknown"

    payload = SExpr("skill-plan", [
        SExpr("skills", [
            SExpr("skill", [
                SExpr("name", [Symbol("error-handling")]),
                SExpr("criticality", [Symbol("high")]),
                SExpr("reasoning", [
                    "SAS macros fail silently; without explicit error trapping the output looks correct but is wrong"
                ]),
            ]),
            SExpr("skill", [
                SExpr("name", [Symbol("macro-variable-scoping")]),
                SExpr("criticality", [Symbol("high")]),
                SExpr("reasoning", [
                    "Global vs local scope is the #1 source of subtle SAS bugs"
                ]),
            ]),
            SExpr("skill", [
                SExpr("name", [Symbol("data-step-optimization")]),
                SExpr("criticality", [Symbol("medium")]),
                SExpr("reasoning", [
                    "Matters for performance but not correctness"
                ]),
            ]),
            SExpr("skill", [
                SExpr("name", [Symbol("proc-sql-awareness")]),
                SExpr("criticality", [Symbol("medium")]),
                SExpr("reasoning", [
                    "Many SAS tasks can be done more cleanly via PROC SQL"
                ]),
            ]),
            SExpr("skill", [
                SExpr("name", [Symbol("comment-generation")]),
                SExpr("criticality", [Symbol("low")]),
                SExpr("reasoning", [
                    "Improves maintainability but not functional correctness"
                ]),
            ]),
        ]),
        SExpr("interactions", [
            SExpr("pair", [
                SExpr("skill-a", [Symbol("error-handling")]),
                SExpr("skill-b", [Symbol("macro-variable-scoping")]),
                SExpr("effect", [Symbol("amplify")]),
            ]),
            SExpr("pair", [
                SExpr("skill-a", [Symbol("data-step-optimization")]),
                SExpr("skill-b", [Symbol("proc-sql-awareness")]),
                SExpr("effect", [Symbol("neutral")]),
            ]),
        ]),
        SExpr("execution-strategy", [
            SExpr("sequence", [
                SExpr("first", [Symbol("validate-inputs")]),
                SExpr("then", [Symbol("generate-macro-skeleton")]),
                SExpr("then", [Symbol("inject-error-handling")]),
                SExpr("finally", [Symbol("optimize-data-steps")]),
            ]),
        ]),
    ])

    return make_response_envelope(
        prompt_id=prompt_id,
        agent="opus-planner",
        status="ok",
        payload=payload,
        confidence=0.85,
        trace=SExpr("trace", [
            SExpr("reasoning-steps", [
                SExpr("step", ["Analyzed 14 known SAS macro failure modes"]),
                SExpr("step", ["Cross-referenced with domain error logs"]),
            ]),
        ]),
    )
