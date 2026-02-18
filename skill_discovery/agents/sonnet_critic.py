"""
Agent: Sonnet-Critic (Track B — Experimentation)

Role: Take a sample of Haiku-Explorer outputs and evaluate actual quality —
not just "did it pass" but "is this production-worthy."

Runs: On 10–20% of Haiku outputs. Medium cost.
"""

from __future__ import annotations

from skill_discovery.sexpr import SExpr, Symbol, make_prompt_envelope, make_response_envelope
from skill_discovery.claude_wrapper import sonnet_thinking, register_mock


async def run_sonnet_critic(
    task_type: str,
    domain: str,
    haiku_output: SExpr,
    test_case: SExpr,
) -> SExpr:
    """
    Build and send the Sonnet-Critic prompt for a single Haiku result.
    Returns the response envelope with calibrated critique.
    """
    context = SExpr("context", [
        SExpr("task-type", [Symbol(task_type)]),
        SExpr("domain", [Symbol(domain)]),
        SExpr("haiku-output", haiku_output.children if hasattr(haiku_output, 'children') else []),
        test_case,
    ])

    instruction = SExpr("instruction", [
        SExpr("evaluate-output", [
            SExpr("check", [
                Symbol("correctness"),
                SExpr("note", ["Does it actually do what the test case requires?"]),
            ]),
            SExpr("check", [
                Symbol("completeness"),
                SExpr("note", ["Are edge cases handled?"]),
            ]),
            SExpr("check", [
                Symbol("production-readiness"),
                SExpr("note", ["Would this survive real data, real scale, real users?"]),
            ]),
            SExpr("check", [
                Symbol("subtle-errors"),
                SExpr("note", ["Things Haiku might miss: off-by-one, encoding, null handling"]),
            ]),
            SExpr("assign-calibrated-score", [
                SExpr("scale", ["0.0 to 1.0"]),
                SExpr("where", ["0.9+ means ship it and below 0.7 means reject"]),
            ]),
        ]),
    ])

    output_spec = SExpr("output-spec", [
        SExpr("critique", [
            SExpr("combo-id", [Symbol("string")]),
            SExpr("test-case-id", [Symbol("string")]),
            SExpr("calibrated-score", [Symbol("float")]),
            SExpr("haiku-was-correct", [Symbol("boolean")]),
            SExpr("issues", [
                SExpr("issue*", [
                    SExpr("severity", [Symbol("high|medium|low")]),
                    SExpr("description", [Symbol("string")]),
                    SExpr("affected-skill", [Symbol("symbol")]),
                ]),
            ]),
        ]),
    ])

    envelope = make_prompt_envelope(
        agent="sonnet-critic",
        phase="critique",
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

@register_mock("sonnet-critic")
def mock_sonnet_critic(prompt: SExpr, thinking: bool, plan: bool) -> SExpr:
    """Return a canned critique response."""
    id_node = prompt.find("id")
    prompt_id = str(id_node.children[0]) if id_node and id_node.children else "unknown"

    payload = SExpr("critique", [
        SExpr("combo-id", ["c-001"]),
        SExpr("test-case-id", ["tc-001"]),
        SExpr("calibrated-score", [0.74]),
        SExpr("haiku-was-correct", [False]),
        SExpr("issues", [
            SExpr("issue", [
                SExpr("severity", [Symbol("high")]),
                SExpr("description", [
                    "Macro resolves correctly for single-level nesting but fails on "
                    "recursive macro calls — edge case not tested"
                ]),
                SExpr("affected-skill", [Symbol("macro-variable-scoping")]),
            ]),
            SExpr("issue", [
                SExpr("severity", [Symbol("low")]),
                SExpr("description", [
                    "Comment block references wrong procedure name"
                ]),
                SExpr("affected-skill", [Symbol("comment-generation")]),
            ]),
        ]),
    ])

    return make_response_envelope(
        prompt_id=prompt_id,
        agent="sonnet-critic",
        status="ok",
        payload=payload,
        confidence=0.88,
        trace=SExpr("trace", [
            SExpr("evaluation-method", ["line-by-line code review against spec"]),
        ]),
    )
