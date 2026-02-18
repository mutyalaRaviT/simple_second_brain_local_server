"""
FastAPI REST endpoints — all accept and return S-expressions.

Content-Type: application/x-sexpr

Endpoints:
  POST /agent/plan          — Run Opus-Planner
  POST /agent/experiment    — Run Haiku-Explorer
  POST /agent/critique      — Run Sonnet-Critic
  POST /agent/spot-check    — Run Opus-Spot-Checker
  POST /agent/correlate     — Run ML-Correlator
  GET  /gate/{name}/status  — Check gate status
  POST /gate/{name}/trigger — Force-fire a gate
  GET  /policy/current      — Get current skill selection policy
  GET  /disagreements       — Get current disagreement flags
  GET  /health              — Health check
"""

from __future__ import annotations

from fastapi import APIRouter, Request, Response, HTTPException

from skill_discovery.sexpr import parse, serialize, SExpr, Symbol
from skill_discovery.claude_wrapper import sonnet_thinking
from skill_discovery.agents.ml_correlator import run_ml_correlator
from skill_discovery.gates.convergence import GateManager, GateName
from skill_discovery.policy import (
    build_skill_selection_policy,
    disagreement_taxonomy_sexpr,
    check_success_criteria,
)


router = APIRouter()

# Shared state for the running system
_gate_manager = GateManager()
_current_policy: SExpr | None = None
_current_ml_output: SExpr | None = None


SEXPR_CONTENT_TYPE = "application/x-sexpr"


def _sexpr_response(node: SExpr) -> Response:
    """Build a Response with S-expression content type."""
    return Response(
        content=serialize(node),
        media_type=SEXPR_CONTENT_TYPE,
    )


async def _read_sexpr_body(request: Request) -> SExpr:
    """Read and parse S-expression from request body."""
    body = await request.body()
    text = body.decode("utf-8").strip()
    if not text:
        raise HTTPException(status_code=400, detail="Empty request body")
    result = parse(text)
    if not isinstance(result, SExpr):
        raise HTTPException(status_code=400, detail="Expected S-expression, got atom")
    return result


# ---------------------------------------------------------------------------
# Agent endpoints
# ---------------------------------------------------------------------------

@router.post("/agent/plan")
async def agent_plan(request: Request):
    """Run Opus-Planner on the given prompt envelope."""
    prompt = await _read_sexpr_body(request)
    response = await sonnet_thinking(prompt)

    # Update gate state
    payload = response.find("payload") or response.find_deep("skill-plan")
    if payload:
        _gate_manager.update_opus_plan(payload)

    return _sexpr_response(response)


@router.post("/agent/experiment")
async def agent_experiment(request: Request):
    """Run Haiku-Explorer on the given prompt envelope."""
    prompt = await _read_sexpr_body(request)
    response = await sonnet_thinking(prompt)

    # Update gate state
    payload = response.find_deep("experiment-results")
    if payload:
        results = payload.find_all("result")
        iterations = len(results) * 4  # approximate
        _gate_manager.add_haiku_results(results, iterations)

    return _sexpr_response(response)


@router.post("/agent/critique")
async def agent_critique(request: Request):
    """Run Sonnet-Critic on the given prompt envelope."""
    prompt = await _read_sexpr_body(request)
    response = await sonnet_thinking(prompt)

    # Update gate state
    payload = response.find_deep("critique")
    if payload:
        _gate_manager.add_critique(payload)

    return _sexpr_response(response)


@router.post("/agent/spot-check")
async def agent_spot_check(request: Request):
    """Run Opus-Spot-Checker on the given prompt envelope."""
    prompt = await _read_sexpr_body(request)
    response = await sonnet_thinking(prompt)

    # Update gate state
    payload = response.find_deep("spot-check-result")
    if payload:
        _gate_manager.add_spot_check(payload)

    return _sexpr_response(response)


@router.post("/agent/correlate")
async def agent_correlate(request: Request):
    """Run ML-Correlator on the given input."""
    global _current_ml_output, _current_policy

    body = await _read_sexpr_body(request)

    # Extract sources from (ml-input ...)
    opus_source = body.find("source")  # first source
    skill_plans = []
    experiment_results = []
    critiques = []
    spot_checks = []

    for source in body.find_all("source"):
        # Each source has a symbol child (agent name) and data
        children = source.children
        if not children:
            continue
        agent_name = children[0].name if isinstance(children[0], Symbol) else ""
        data_nodes = [c for c in children[1:] if isinstance(c, SExpr)]

        if agent_name == "opus-planner":
            skill_plans.extend(data_nodes)
        elif agent_name == "haiku-explorer":
            experiment_results.extend(data_nodes)
        elif agent_name == "sonnet-critic":
            critiques.extend(data_nodes)
        elif agent_name == "opus-spot-checker":
            spot_checks.extend(data_nodes)

    ml_output = run_ml_correlator(skill_plans, experiment_results, critiques, spot_checks)
    _current_ml_output = ml_output
    _gate_manager.set_ml_output(ml_output)

    # Build policy from ML output
    _current_policy = build_skill_selection_policy(ml_output)
    _gate_manager.set_policy(_current_policy)

    return _sexpr_response(ml_output)


# ---------------------------------------------------------------------------
# Gate endpoints
# ---------------------------------------------------------------------------

@router.get("/gate/{gate_name}/status")
async def gate_status(gate_name: str):
    """Check gate status."""
    try:
        gn = GateName(gate_name)
    except ValueError:
        raise HTTPException(status_code=404, detail=f"Unknown gate: {gate_name}")
    return _sexpr_response(_gate_manager.gate_status(gn))


@router.post("/gate/{gate_name}/trigger")
async def gate_trigger(gate_name: str, request: Request):
    """Force-trigger a gate."""
    try:
        gn = GateName(gate_name)
    except ValueError:
        raise HTTPException(status_code=404, detail=f"Unknown gate: {gate_name}")

    body_bytes = await request.body()
    force = False
    if body_bytes:
        body = parse(body_bytes.decode("utf-8"))
        if isinstance(body, SExpr):
            force_node = body.find("force")
            if force_node and force_node.children:
                force = force_node.children[0] is True

    if force:
        result = _gate_manager.check_gate(gn)
    else:
        result = _gate_manager.check_gate(gn)

    return _sexpr_response(result)


@router.get("/gates")
async def all_gates():
    """Get status of all gates."""
    return _sexpr_response(_gate_manager.all_statuses())


# ---------------------------------------------------------------------------
# Policy endpoints
# ---------------------------------------------------------------------------

@router.get("/policy/current")
async def current_policy():
    """Get current skill selection policy."""
    if _current_policy is None:
        return _sexpr_response(SExpr("skill-selection-policy", [
            SExpr("status", [Symbol("not-yet-computed")]),
        ]))
    return _sexpr_response(_current_policy)


@router.get("/disagreements")
async def disagreements():
    """Get current disagreement flags."""
    if _current_ml_output is None:
        return _sexpr_response(SExpr("disagreement-flags", [
            SExpr("status", [Symbol("not-yet-computed")]),
        ]))
    flags = _current_ml_output.find("disagreement-flags")
    if flags:
        return _sexpr_response(flags)
    return _sexpr_response(SExpr("disagreement-flags", []))


@router.get("/disagreement-taxonomy")
async def taxonomy():
    """Get the full disagreement taxonomy definition."""
    return _sexpr_response(disagreement_taxonomy_sexpr())


@router.get("/health")
async def health():
    """Health check."""
    return _sexpr_response(SExpr("health", [
        SExpr("status", [Symbol("ok")]),
        SExpr("gates", [_gate_manager.all_statuses()]),
    ]))
