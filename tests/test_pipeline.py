"""Tests for the pipeline orchestrator and agents."""

import pytest
import asyncio
from skill_discovery.sexpr import SExpr, Symbol
from skill_discovery.pipeline import run_pipeline, run_thinking_mode_sweep
from skill_discovery.claude_wrapper import sonnet_thinking, claude_sonnet
from skill_discovery.agents.ml_correlator import run_ml_correlator
from skill_discovery.gates.convergence import GateManager, GateName
from skill_discovery.policy import (
    build_skill_selection_policy,
    disagreement_taxonomy_sexpr,
    check_success_criteria,
)

# Import agents to register mocks
import skill_discovery.agents.opus_planner       # noqa: F401
import skill_discovery.agents.haiku_explorer      # noqa: F401
import skill_discovery.agents.sonnet_critic       # noqa: F401
import skill_discovery.agents.opus_spot_checker   # noqa: F401


@pytest.fixture
def event_loop():
    loop = asyncio.new_event_loop()
    yield loop
    loop.close()


class TestClaudeWrapper:
    @pytest.mark.asyncio
    async def test_sonnet_thinking_returns_response(self):
        from skill_discovery.sexpr import make_prompt_envelope
        prompt = make_prompt_envelope(
            agent="opus-planner",
            phase="planning",
            thinking=True,
            plan=False,
            context=SExpr("context", []),
            instruction=SExpr("instruction", []),
            output_spec=SExpr("output-spec", []),
        )
        response = await sonnet_thinking(prompt)
        assert isinstance(response, SExpr)
        assert response.tag == "response-envelope"

    @pytest.mark.asyncio
    async def test_unknown_agent_gets_default_mock(self):
        from skill_discovery.sexpr import make_prompt_envelope
        prompt = make_prompt_envelope(
            agent="nonexistent-agent",
            phase="test",
            thinking=True,
            plan=False,
            context=SExpr("context", []),
            instruction=SExpr("instruction", []),
            output_spec=SExpr("output-spec", []),
        )
        response = await sonnet_thinking(prompt)
        assert response.find_deep("mock-payload") is not None


class TestGateManager:
    def test_initial_state_all_gates_unmet(self):
        gm = GateManager()
        for name in GateName:
            status = gm.gate_status(name)
            met = status.find("met")
            assert met is not None
            assert met.children[0] is False

    def test_plan_ready_gate(self):
        gm = GateManager()
        plan = SExpr("skill-plan", [SExpr("skills", [])])
        gm.update_opus_plan(plan)
        result = gm.check_gate(GateName.PLAN_READY)
        assert result.tag == "gate-output"

    def test_batch_complete_gate(self):
        gm = GateManager()
        gm.add_haiku_results([SExpr("result", [])], 100)
        result = gm.check_gate(GateName.BATCH_COMPLETE)
        assert result.tag == "gate-output"

    def test_policy_convergence_not_ready(self):
        gm = GateManager()
        status = gm.gate_status(GateName.POLICY_CONVERGENCE)
        met = status.find("met")
        assert met.children[0] is False
        waiting = status.find("waiting-on")
        assert len(waiting.children) > 0


class TestMLCorrelator:
    def test_correlator_with_mock_data(self):
        # Build mock data matching the contract
        plan = SExpr("skill-plan", [
            SExpr("skills", [
                SExpr("skill", [
                    SExpr("name", [Symbol("error-handling")]),
                    SExpr("criticality", [Symbol("high")]),
                ]),
                SExpr("skill", [
                    SExpr("name", [Symbol("macro-variable-scoping")]),
                    SExpr("criticality", [Symbol("high")]),
                ]),
            ]),
            SExpr("interactions", [
                SExpr("pair", [
                    SExpr("skill-a", [Symbol("error-handling")]),
                    SExpr("skill-b", [Symbol("macro-variable-scoping")]),
                    SExpr("effect", [Symbol("amplify")]),
                ]),
            ]),
        ])

        experiment = SExpr("experiment-results", [
            SExpr("results", [
                SExpr("result", [
                    SExpr("skills", [Symbol("error-handling"), Symbol("macro-variable-scoping")]),
                    SExpr("outcomes", [
                        SExpr("outcome", [
                            SExpr("pass", [True]),
                            SExpr("confidence", [0.9]),
                        ]),
                    ]),
                ]),
            ]),
        ])

        critique = SExpr("critique", [
            SExpr("issues", [
                SExpr("issue", [
                    SExpr("affected-skill", [Symbol("macro-variable-scoping")]),
                    SExpr("severity", [Symbol("high")]),
                ]),
            ]),
        ])

        spot = SExpr("spot-check-result", [
            SExpr("override-recommendations", [
                SExpr("override", [
                    SExpr("target", [Symbol("haiku-explorer")]),
                ]),
            ]),
        ])

        result = run_ml_correlator([plan], [experiment], [critique], [spot])
        assert result.tag == "ml-output"
        assert result.find("skill-importance-ranking") is not None
        assert result.find("disagreement-flags") is not None
        assert result.find("interaction-effects") is not None


class TestPolicy:
    def test_disagreement_taxonomy(self):
        tax = disagreement_taxonomy_sexpr()
        assert tax.tag == "disagreement-types"
        assert len(tax.children) > 0

    def test_success_criteria_all_pass(self):
        result = check_success_criteria(
            consecutive_stable=3,
            agreement_ratio=0.80,
            critic_accuracy=0.95,
            false_positive_rate=0.10,
            iteration_cycles=3,
        )
        overall = result.find("overall")
        assert overall.children[0] == Symbol("pass")

    def test_success_criteria_some_fail(self):
        result = check_success_criteria(
            consecutive_stable=1,
            agreement_ratio=0.50,
            critic_accuracy=0.95,
            false_positive_rate=0.10,
            iteration_cycles=3,
        )
        overall = result.find("overall")
        assert overall.children[0] == Symbol("fail")


class TestPipeline:
    @pytest.mark.asyncio
    async def test_full_pipeline_runs(self):
        result = await run_pipeline(max_cycles=2)
        assert isinstance(result, SExpr)
        assert result.tag == "pipeline-result"
        status = result.find("status")
        assert status is not None

    @pytest.mark.asyncio
    async def test_thinking_sweep(self):
        result = await run_thinking_mode_sweep()
        assert result.tag == "convergence-map"
        assert result.find("tier-1") is not None
        assert result.find("tier-2") is not None
        assert result.find("tier-3") is not None
