"""
Convergence Gates — synchronization points for parallel agents.

Gates:
  1. plan-ready       — Opus-Planner completed
  2. batch-complete   — Haiku-Explorer hit min iterations
  3. critique-complete — Sonnet-Critic finished its sample
  4. policy-convergence — ML-Correlator has all sources + agreement threshold met
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Awaitable

from skill_discovery.sexpr import SExpr, Symbol


class GateName(str, Enum):
    PLAN_READY = "plan-ready"
    BATCH_COMPLETE = "batch-complete"
    CRITIQUE_COMPLETE = "critique-complete"
    POLICY_CONVERGENCE = "policy-convergence"


@dataclass
class GateCondition:
    """A single condition that must be true for a gate to fire."""
    agent: str
    check: str  # human-readable description
    predicate: Callable[["GateState"], bool]


@dataclass
class GateState:
    """Shared state across all gates. Updated as agents produce output."""
    opus_plan: SExpr | None = None
    haiku_iterations: int = 0
    haiku_results: list[SExpr] = field(default_factory=list)
    sonnet_critiques: list[SExpr] = field(default_factory=list)
    spot_checks: list[SExpr] = field(default_factory=list)
    ml_output: SExpr | None = None
    agreement_ratio: float = 0.0
    policy: SExpr | None = None
    consecutive_stable_runs: int = 0


@dataclass
class Gate:
    """
    A convergence gate. Fires when all conditions are met.
    On fire, runs the produce callback and unblocks downstream agents.
    """
    name: GateName
    conditions: list[GateCondition]
    produce: Callable[[GateState], SExpr] | None = None
    _fired: bool = False

    def check(self, state: GateState) -> bool:
        """Check if all conditions are satisfied."""
        return all(c.predicate(state) for c in self.conditions)

    @property
    def fired(self) -> bool:
        return self._fired

    def fire(self, state: GateState) -> SExpr:
        """Fire the gate and produce output."""
        self._fired = True
        if self.produce:
            return self.produce(state)
        return SExpr("gate-status", [
            SExpr("name", [Symbol(self.name.value)]),
            SExpr("met", [True]),
        ])

    def status(self, state: GateState) -> SExpr:
        """Return current gate status as S-expression."""
        met = self.check(state)
        waiting_on = []
        for cond in self.conditions:
            if not cond.predicate(state):
                waiting_on.append(SExpr("condition", [
                    SExpr("agent", [Symbol(cond.agent)]),
                    SExpr("check", [cond.check]),
                ]))
        return SExpr("gate-status", [
            SExpr("name", [Symbol(self.name.value)]),
            SExpr("met", [met]),
            SExpr("fired", [self._fired]),
            SExpr("waiting-on", waiting_on),
        ])

    def reset(self):
        """Reset gate for re-evaluation (used in iteration loops)."""
        self._fired = False


# ---------------------------------------------------------------------------
# Gate definitions
# ---------------------------------------------------------------------------

def _produce_plan_ready(state: GateState) -> SExpr:
    """Gate 1 output: skill pool + execution strategy from the plan."""
    plan = state.opus_plan
    skills_node = plan.find_deep("skills") if plan else None
    strategy_node = plan.find_deep("execution-strategy") if plan else None
    return SExpr("gate-output", [
        SExpr("gate", [Symbol("plan-ready")]),
        SExpr("skill-pool", skills_node.children[:] if skills_node else []),
        SExpr("execution-strategy", strategy_node.children[:] if strategy_node else []),
    ])


def _produce_batch_complete(state: GateState) -> SExpr:
    """Gate 2 output: the collected experiment batch."""
    return SExpr("gate-output", [
        SExpr("gate", [Symbol("batch-complete")]),
        SExpr("experiment-batch", [
            SExpr("total-results", [len(state.haiku_results)]),
            SExpr("total-iterations", [state.haiku_iterations]),
        ]),
    ])


def _produce_critique_complete(state: GateState) -> SExpr:
    """Gate 3 output: calibrated results from critic."""
    return SExpr("gate-output", [
        SExpr("gate", [Symbol("critique-complete")]),
        SExpr("calibrated-results", [
            SExpr("total-critiques", [len(state.sonnet_critiques)]),
        ]),
    ])


def _produce_policy_convergence(state: GateState) -> SExpr:
    """Gate 4 output: the final skill selection policy."""
    if state.agreement_ratio >= 0.75:
        return SExpr("gate-output", [
            SExpr("gate", [Symbol("policy-convergence")]),
            SExpr("decision", [Symbol("publish-policy")]),
            SExpr("agreement-ratio", [state.agreement_ratio]),
            SExpr("policy", state.policy.children[:] if state.policy else []),
        ])
    else:
        return SExpr("gate-output", [
            SExpr("gate", [Symbol("policy-convergence")]),
            SExpr("decision", [Symbol("need-more-data")]),
            SExpr("agreement-ratio", [state.agreement_ratio]),
            SExpr("action", [
                SExpr("trigger", [
                    SExpr("agent", [Symbol("haiku-explorer")]),
                    SExpr("additional-iterations", [50]),
                    SExpr("note", ["Need more data where agents disagree"]),
                ]),
            ]),
        ])


GATE_PLAN_READY = Gate(
    name=GateName.PLAN_READY,
    conditions=[
        GateCondition(
            agent="opus-planner",
            check="opus-planner has completed with status ok",
            predicate=lambda s: s.opus_plan is not None,
        ),
    ],
    produce=_produce_plan_ready,
)

GATE_BATCH_COMPLETE = Gate(
    name=GateName.BATCH_COMPLETE,
    conditions=[
        GateCondition(
            agent="haiku-explorer",
            check="haiku-explorer has run at least 100 iterations",
            predicate=lambda s: s.haiku_iterations >= 100,
        ),
    ],
    produce=_produce_batch_complete,
)

GATE_CRITIQUE_COMPLETE = Gate(
    name=GateName.CRITIQUE_COMPLETE,
    conditions=[
        GateCondition(
            agent="sonnet-critic",
            check="sonnet-critic has completed its sample",
            predicate=lambda s: len(s.sonnet_critiques) > 0,
        ),
    ],
    produce=_produce_critique_complete,
)

GATE_POLICY_CONVERGENCE = Gate(
    name=GateName.POLICY_CONVERGENCE,
    conditions=[
        GateCondition(
            agent="ml-correlator",
            check="ml-correlator has data from opus-planner",
            predicate=lambda s: s.opus_plan is not None,
        ),
        GateCondition(
            agent="ml-correlator",
            check="ml-correlator has data from haiku-explorer",
            predicate=lambda s: len(s.haiku_results) > 0,
        ),
        GateCondition(
            agent="ml-correlator",
            check="ml-correlator has data from sonnet-critic",
            predicate=lambda s: len(s.sonnet_critiques) > 0,
        ),
        GateCondition(
            agent="ml-correlator",
            check="at least 3 spot checks completed",
            predicate=lambda s: len(s.spot_checks) >= 3,
        ),
    ],
    produce=_produce_policy_convergence,
)

ALL_GATES = {
    GateName.PLAN_READY: GATE_PLAN_READY,
    GateName.BATCH_COMPLETE: GATE_BATCH_COMPLETE,
    GateName.CRITIQUE_COMPLETE: GATE_CRITIQUE_COMPLETE,
    GateName.POLICY_CONVERGENCE: GATE_POLICY_CONVERGENCE,
}


# ---------------------------------------------------------------------------
# Gate manager — runs the pipeline
# ---------------------------------------------------------------------------

class GateManager:
    """Manages gate evaluation and the iteration loop."""

    def __init__(self):
        self.state = GateState()
        self.gates = {name: Gate(
            name=g.name,
            conditions=g.conditions,
            produce=g.produce,
        ) for name, g in ALL_GATES.items()}

    def update_opus_plan(self, plan: SExpr):
        self.state.opus_plan = plan

    def add_haiku_results(self, results: list[SExpr], iterations: int):
        self.state.haiku_results.extend(results)
        self.state.haiku_iterations += iterations

    def add_critique(self, critique: SExpr):
        self.state.sonnet_critiques.append(critique)

    def add_spot_check(self, spot_check: SExpr):
        self.state.spot_checks.append(spot_check)

    def set_ml_output(self, ml_output: SExpr):
        self.state.ml_output = ml_output
        # Compute agreement ratio from ML output
        self.state.agreement_ratio = self._compute_agreement(ml_output)

    def set_policy(self, policy: SExpr):
        self.state.policy = policy

    def check_gate(self, gate_name: GateName) -> SExpr:
        """Check and optionally fire a gate."""
        gate = self.gates[gate_name]
        if gate.check(self.state) and not gate.fired:
            return gate.fire(self.state)
        return gate.status(self.state)

    def gate_status(self, gate_name: GateName) -> SExpr:
        """Get status without firing."""
        return self.gates[gate_name].status(self.state)

    def all_statuses(self) -> SExpr:
        """Status of all gates."""
        return SExpr("all-gate-statuses", [
            self.gates[name].status(self.state)
            for name in GateName
        ])

    def needs_more_iterations(self) -> bool:
        """Check if policy convergence gate says we need more data."""
        return (
            self.state.agreement_ratio < 0.75
            and self.state.haiku_iterations > 0
        )

    def _compute_agreement(self, ml_output: SExpr) -> float:
        """Compute agreement ratio from ML-Correlator output."""
        flags = ml_output.find("disagreement-flags")
        if not flags:
            return 1.0
        total = len(flags.children)
        if total == 0:
            return 1.0
        agrees = sum(
            1 for f in flags.children
            if isinstance(f, SExpr) and f.find("type")
            and f.find("type").children
            and hasattr(f.find("type").children[0], 'name')
            and f.find("type").children[0].name == "all-agree"
        )
        return agrees / total
