"""
Agent: Haiku-Explorer (Track B — Experimentation)

Role: Run cheap, high-volume experiments. Test skill combinations against
task instances. Produce raw pass/fail + timing data.

Runs: Hundreds of iterations per task category. Cheap, continuous.
"""

from __future__ import annotations

import uuid

from skill_discovery.sexpr import SExpr, Symbol, make_prompt_envelope, make_response_envelope
from skill_discovery.claude_wrapper import sonnet_thinking, register_mock


async def run_haiku_explorer(
    task_type: str,
    domain: str,
    skill_pool: list[str],
    test_cases: list[SExpr],
    max_iterations: int = 200,
) -> SExpr:
    """
    Build and send the Haiku-Explorer prompt. Returns the response envelope.
    """
    context = SExpr("context", [
        SExpr("task-type", [Symbol(task_type)]),
        SExpr("domain", [Symbol(domain)]),
        SExpr("constraints", [
            SExpr("max-iterations", [max_iterations]),
            SExpr("skill-pool", [SExpr("skill", [Symbol(s)]) for s in skill_pool]),
            SExpr("test-cases", test_cases),
        ]),
    ])

    instruction = SExpr("instruction", [
        SExpr("run-experiments", [
            SExpr("vary", [
                Symbol("skill-combinations"),
                SExpr("method", [Symbol("combinatorial-with-random-sampling")]),
            ]),
            SExpr("for-each-combination", [
                SExpr("attempt-task"),
                SExpr("record", [
                    SExpr("skills-used", [Symbol("list")]),
                    SExpr("pass-fail", [Symbol("boolean")]),
                    SExpr("output-hash", [Symbol("string")]),
                    SExpr("duration-ms", [Symbol("integer")]),
                    SExpr("self-assessed-confidence", [Symbol("float")]),
                ]),
            ]),
        ]),
    ])

    output_spec = SExpr("output-spec", [
        SExpr("experiment-results", [
            SExpr("results", [
                SExpr("result*", [
                    SExpr("combo-id", [Symbol("string")]),
                    SExpr("skills", [Symbol("list")]),
                    SExpr("outcomes", [
                        SExpr("outcome*", [
                            SExpr("test-case-id", [Symbol("string")]),
                            SExpr("pass", [Symbol("boolean")]),
                            SExpr("duration-ms", [Symbol("integer")]),
                            SExpr("confidence", [Symbol("float")]),
                        ]),
                    ]),
                ]),
            ]),
        ]),
    ])

    envelope = make_prompt_envelope(
        agent="haiku-explorer",
        phase="experimentation",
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

@register_mock("haiku-explorer")
def mock_haiku_explorer(prompt: SExpr, thinking: bool, plan: bool) -> SExpr:
    """Return canned experiment results."""
    id_node = prompt.find("id")
    prompt_id = str(id_node.children[0]) if id_node and id_node.children else "unknown"

    payload = SExpr("experiment-results", [
        SExpr("results", [
            SExpr("result", [
                SExpr("combo-id", ["c-001"]),
                SExpr("skills", [Symbol("error-handling"), Symbol("macro-variable-scoping")]),
                SExpr("outcomes", [
                    SExpr("outcome", [
                        SExpr("test-case-id", ["tc-001"]),
                        SExpr("pass", [True]),
                        SExpr("duration-ms", [340]),
                        SExpr("confidence", [0.92]),
                    ]),
                    SExpr("outcome", [
                        SExpr("test-case-id", ["tc-002"]),
                        SExpr("pass", [True]),
                        SExpr("duration-ms", [410]),
                        SExpr("confidence", [0.88]),
                    ]),
                ]),
            ]),
            SExpr("result", [
                SExpr("combo-id", ["c-002"]),
                SExpr("skills", [Symbol("error-handling"), Symbol("data-step-optimization")]),
                SExpr("outcomes", [
                    SExpr("outcome", [
                        SExpr("test-case-id", ["tc-001"]),
                        SExpr("pass", [False]),
                        SExpr("duration-ms", [520]),
                        SExpr("confidence", [0.45]),
                    ]),
                    SExpr("outcome", [
                        SExpr("test-case-id", ["tc-002"]),
                        SExpr("pass", [True]),
                        SExpr("duration-ms", [390]),
                        SExpr("confidence", [0.71]),
                    ]),
                ]),
            ]),
            SExpr("result", [
                SExpr("combo-id", ["c-003"]),
                SExpr("skills", [
                    Symbol("error-handling"),
                    Symbol("macro-variable-scoping"),
                    Symbol("proc-sql-awareness"),
                ]),
                SExpr("outcomes", [
                    SExpr("outcome", [
                        SExpr("test-case-id", ["tc-001"]),
                        SExpr("pass", [True]),
                        SExpr("duration-ms", [380]),
                        SExpr("confidence", [0.95]),
                    ]),
                    SExpr("outcome", [
                        SExpr("test-case-id", ["tc-002"]),
                        SExpr("pass", [True]),
                        SExpr("duration-ms", [440]),
                        SExpr("confidence", [0.91]),
                    ]),
                ]),
            ]),
        ]),
    ])

    return make_response_envelope(
        prompt_id=prompt_id,
        agent="haiku-explorer",
        status="ok",
        payload=payload,
        confidence=0.90,
        trace=SExpr("trace", [
            SExpr("meta", [
                SExpr("total-combos-tested", [47]),
                SExpr("total-iterations", [200]),
                SExpr("wall-clock-ms", [12400]),
            ]),
        ]),
    )
