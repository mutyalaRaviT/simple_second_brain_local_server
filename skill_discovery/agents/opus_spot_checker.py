"""
Agent: Opus-Spot-Checker (Track A — Planning)

Role: Random deep audit on a small sample (5–10%). The "trust but verify"
layer. Checks both Haiku's work AND Sonnet-Critic's judgments.

Runs: Infrequent. Expensive. High-authority.
"""

from __future__ import annotations

from skill_discovery.sexpr import SExpr, Symbol, make_prompt_envelope, make_response_envelope
from skill_discovery.claude_wrapper import sonnet_thinking, register_mock


async def run_opus_spot_checker(
    task_type: str,
    domain: str,
    haiku_output: SExpr,
    sonnet_critique: SExpr,
    original_test_case: SExpr,
) -> SExpr:
    """
    Build and send the Opus-Spot-Checker prompt.
    Returns the response envelope with deep audit results.
    """
    context = SExpr("context", [
        SExpr("task-type", [Symbol(task_type)]),
        SExpr("domain", [Symbol(domain)]),
        SExpr("haiku-output", haiku_output.children[:] if hasattr(haiku_output, 'children') else []),
        SExpr("sonnet-critique", sonnet_critique.children[:] if hasattr(sonnet_critique, 'children') else []),
        SExpr("original-test-case", original_test_case.children[:] if hasattr(original_test_case, 'children') else []),
    ])

    instruction = SExpr("instruction", [
        SExpr("deep-audit", [
            SExpr("verify", [
                Symbol("haiku-output-against-spec"),
            ]),
            SExpr("verify", [
                Symbol("sonnet-critique-accuracy"),
                SExpr("note", ["Did Sonnet catch everything? Did it false-flag anything?"]),
            ]),
            SExpr("assess", [
                Symbol("overall-system-calibration"),
                SExpr("note", ["Is the pipeline producing reliable signals?"]),
            ]),
        ]),
    ])

    output_spec = SExpr("output-spec", [
        SExpr("spot-check-result", [
            SExpr("haiku-output-quality", [Symbol("float")]),
            SExpr("sonnet-critique-accuracy", [Symbol("float")]),
            SExpr("system-calibration-notes", [Symbol("sexpr")]),
            SExpr("override-recommendations", [Symbol("sexpr*")]),
        ]),
    ])

    envelope = make_prompt_envelope(
        agent="opus-spot-checker",
        phase="validation",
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

@register_mock("opus-spot-checker")
def mock_opus_spot_checker(prompt: SExpr, thinking: bool, plan: bool) -> SExpr:
    """Return canned spot-check results."""
    id_node = prompt.find("id")
    prompt_id = str(id_node.children[0]) if id_node and id_node.children else "unknown"

    payload = SExpr("spot-check-result", [
        SExpr("haiku-output-quality", [0.72]),
        SExpr("sonnet-critique-accuracy", [0.91]),
        SExpr("system-calibration-notes", [
            SExpr("observation", [
                "Sonnet-Critic correctly identified the recursive macro issue that Haiku missed"
            ]),
            SExpr("observation", [
                "Haiku self-assessment confidence (0.92) was over-calibrated — actual quality was 0.72"
            ]),
            SExpr("recommendation", [
                "Apply a 0.8x multiplier to Haiku confidence scores for macro-scoping tasks"
            ]),
        ]),
        SExpr("override-recommendations", [
            SExpr("override", [
                SExpr("target", [Symbol("haiku-explorer")]),
                SExpr("action", [
                    "Add recursive macro call test cases to the test suite"
                ]),
            ]),
            SExpr("override", [
                SExpr("target", [Symbol("sonnet-critic")]),
                SExpr("action", [
                    "Sonnet correctly flagged the issue — no override needed"
                ]),
            ]),
        ]),
    ])

    return make_response_envelope(
        prompt_id=prompt_id,
        agent="opus-spot-checker",
        status="ok",
        payload=payload,
        confidence=0.93,
        trace=SExpr("trace", [
            SExpr("audit-method", ["Full re-execution against spec + critique cross-check"]),
        ]),
    )
