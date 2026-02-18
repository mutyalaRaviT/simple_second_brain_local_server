"""
Pipeline Orchestrator — runs the full parallel agent execution timeline.

    T=0  Opus-Planner starts + Haiku-Explorer starts with seed skills
    T=1  Opus-Planner completes → Gate 1 fires → Haiku gets enriched pool
    T=2  Haiku hits 100 iterations → Gate 2 fires → Sonnet-Critic + ML start
    T=3  Sonnet-Critic completes → Gate 3 fires → Opus-Spot-Checker + ML refresh
    T=4  Spot-Checker completes → Gate 4 evaluates
    T=4a If agreement >= 75%: publish policy. Else: loop.
    T=5  Policy in production.
"""

from __future__ import annotations

import asyncio

from skill_discovery.sexpr import SExpr, Symbol
from skill_discovery.agents.opus_planner import run_opus_planner
from skill_discovery.agents.haiku_explorer import run_haiku_explorer
from skill_discovery.agents.sonnet_critic import run_sonnet_critic
from skill_discovery.agents.opus_spot_checker import run_opus_spot_checker
from skill_discovery.agents.ml_correlator import run_ml_correlator
from skill_discovery.gates.convergence import GateManager, GateName
from skill_discovery.policy import build_skill_selection_policy, check_success_criteria
from skill_discovery.claude_wrapper import run_thinking_sweep


async def run_pipeline(
    task_type: str = "sas-macro-generation",
    domain: str = "lineageq",
    max_cycles: int = 5,
    seed_skills: list[str] | None = None,
    must_include: list[str] | None = None,
    domain_knowledge: list[str] | None = None,
) -> SExpr:
    """
    Run the full multi-agent pipeline.

    Returns the final (skill-selection-policy ...) or an error envelope.
    """
    seed_skills = seed_skills or ["error-handling", "macro-variable-scoping"]
    must_include = must_include or ["error-handling"]
    domain_knowledge = domain_knowledge or ["sas", "mainframe", "cobol"]

    gm = GateManager()
    test_cases = _make_test_cases()

    # ---- T=0: Launch Opus-Planner and Haiku-Explorer in parallel ----
    opus_task = run_opus_planner(
        task_type=task_type,
        domain=domain,
        must_include=must_include,
        domain_knowledge=domain_knowledge,
    )
    haiku_task = run_haiku_explorer(
        task_type=task_type,
        domain=domain,
        skill_pool=seed_skills,
        test_cases=test_cases,
        max_iterations=100,
    )
    opus_response, haiku_response = await asyncio.gather(opus_task, haiku_task)

    # ---- T=1: Gate 1 — Plan Ready ----
    opus_payload = opus_response.find_deep("skill-plan") or opus_response
    gm.update_opus_plan(opus_payload)
    gate1 = gm.check_gate(GateName.PLAN_READY)

    # Extract enriched skill pool from plan
    enriched_skills = _extract_skill_pool(opus_payload) or seed_skills

    # ---- T=2: Gate 2 — Batch Complete ----
    haiku_payload = haiku_response.find_deep("experiment-results") or haiku_response
    results = haiku_payload.find_all("result") if hasattr(haiku_payload, 'find_all') else []
    gm.add_haiku_results(results, 100)
    gate2 = gm.check_gate(GateName.BATCH_COMPLETE)

    # ---- Iteration loop ----
    for cycle in range(max_cycles):
        # Run Sonnet-Critic on sample + ML-Correlator in parallel
        critic_task = run_sonnet_critic(
            task_type=task_type,
            domain=domain,
            haiku_output=haiku_payload,
            test_case=test_cases[0] if test_cases else SExpr("test-case", []),
        )
        critic_response = await critic_task

        critique_payload = critic_response.find_deep("critique") or critic_response
        gm.add_critique(critique_payload)
        gm.check_gate(GateName.CRITIQUE_COMPLETE)

        # ---- T=3: Opus-Spot-Checker ----
        spot_response = await run_opus_spot_checker(
            task_type=task_type,
            domain=domain,
            haiku_output=haiku_payload,
            sonnet_critique=critique_payload,
            original_test_case=test_cases[0] if test_cases else SExpr("test-case", []),
        )
        spot_payload = spot_response.find_deep("spot-check-result") or spot_response
        gm.add_spot_check(spot_payload)

        # ---- ML-Correlator ----
        ml_output = run_ml_correlator(
            skill_plans=[opus_payload],
            experiment_results=[haiku_payload],
            critiques=[critique_payload],
            spot_checks=[spot_payload],
        )
        gm.set_ml_output(ml_output)

        # Build policy
        policy = build_skill_selection_policy(ml_output)
        gm.set_policy(policy)

        # ---- T=4: Gate 4 — Policy Convergence ----
        gate4 = gm.check_gate(GateName.POLICY_CONVERGENCE)

        if not gm.needs_more_iterations():
            # Success — return the policy
            return SExpr("pipeline-result", [
                SExpr("status", [Symbol("converged")]),
                SExpr("cycles", [cycle + 1]),
                policy,
                ml_output,
                gm.all_statuses(),
            ])

        # Need more data — run additional Haiku iterations
        extra_haiku = await run_haiku_explorer(
            task_type=task_type,
            domain=domain,
            skill_pool=enriched_skills,
            test_cases=test_cases,
            max_iterations=50,
        )
        extra_payload = extra_haiku.find_deep("experiment-results") or extra_haiku
        extra_results = extra_payload.find_all("result") if hasattr(extra_payload, 'find_all') else []
        gm.add_haiku_results(extra_results, 50)
        haiku_payload = extra_payload

    # Max cycles exceeded
    return SExpr("pipeline-result", [
        SExpr("status", [Symbol("max-cycles-exceeded")]),
        SExpr("cycles", [max_cycles]),
        gm.state.policy or SExpr("policy", [Symbol("none")]),
        gm.all_statuses(),
    ])


async def run_thinking_mode_sweep(
    task_type: str = "sas-macro-generation",
    domain: str = "lineageq",
) -> SExpr:
    """
    Run all agents at each thinking budget level to build the
    convergence-by-depth map.
    """
    from skill_discovery.sexpr import make_prompt_envelope

    # Build a representative prompt
    prompt = make_prompt_envelope(
        agent="opus-planner",
        phase="planning",
        thinking=True,
        plan=False,
        context=SExpr("context", [
            SExpr("task-type", [Symbol(task_type)]),
            SExpr("domain", [Symbol(domain)]),
        ]),
        instruction=SExpr("instruction", [
            SExpr("analyze-task-type", [
                SExpr("identify-required-skills"),
            ]),
        ]),
        output_spec=SExpr("output-spec", [SExpr("skill-plan")]),
    )

    results = await run_thinking_sweep(prompt)

    # Build convergence map
    all_mode_skills = set()
    thinking_mode_skills = set()
    deep_think_skills = set()

    for mode, response in results.items():
        skills = _extract_skill_names(response)
        if mode == "no-think":
            all_mode_skills = skills
        elif mode == "standard-think":
            thinking_mode_skills = skills - all_mode_skills
        elif mode == "deep-think":
            deep_think_skills = skills - all_mode_skills - thinking_mode_skills

    return SExpr("convergence-map", [
        SExpr("tier-1", [
            SExpr("skills-in-all-modes", [Symbol(s) for s in all_mode_skills]),
            SExpr("interpretation", ["Core skills — always include"]),
        ]),
        SExpr("tier-2", [
            SExpr("skills-in-thinking-modes-only", [Symbol(s) for s in thinking_mode_skills]),
            SExpr("interpretation", ["Important but non-obvious"]),
        ]),
        SExpr("tier-3", [
            SExpr("skills-in-deep-think-only", [Symbol(s) for s in deep_think_skills]),
            SExpr("interpretation", ["Edge-case skills — include when budget allows"]),
        ]),
    ])


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_test_cases() -> list[SExpr]:
    """Create sample test cases."""
    return [
        SExpr("case", [
            SExpr("id", ["tc-001"]),
            SExpr("input", [SExpr("sas-task", [
                SExpr("type", [Symbol("macro-generation")]),
                SExpr("description", ["Generate a parameterized SAS macro for data validation"]),
            ])]),
            SExpr("expected", [SExpr("output", [
                SExpr("has-error-handling", [True]),
                SExpr("has-parameter-validation", [True]),
            ])]),
        ]),
        SExpr("case", [
            SExpr("id", ["tc-002"]),
            SExpr("input", [SExpr("sas-task", [
                SExpr("type", [Symbol("proc-sql-query")]),
                SExpr("description", ["Convert a complex data step to PROC SQL"]),
            ])]),
            SExpr("expected", [SExpr("output", [
                SExpr("sql-valid", [True]),
                SExpr("equivalent-output", [True]),
            ])]),
        ]),
    ]


def _extract_skill_pool(plan: SExpr) -> list[str]:
    """Extract skill names from an Opus plan."""
    skills = []
    for skill_node in plan.find_all_deep("skill"):
        name_node = skill_node.find("name")
        if name_node and name_node.children:
            child = name_node.children[0]
            if isinstance(child, Symbol):
                skills.append(child.name)
    return skills


def _extract_skill_names(response: SExpr) -> set[str]:
    """Extract all skill names from any response envelope."""
    names = set()
    for skill_node in response.find_all_deep("skill"):
        name_node = skill_node.find("name")
        if name_node and name_node.children:
            child = name_node.children[0]
            if isinstance(child, Symbol):
                names.add(child.name)
    # Also check direct symbol children of skills nodes
    for skills_node in response.find_all_deep("skills"):
        for child in skills_node.children:
            if isinstance(child, Symbol):
                names.add(child.name)
    return names
