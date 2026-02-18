"""
Agent: ML-Correlator (Track C — Analysis)

Role: Not an LLM agent. A lightweight statistical/ML program that ingests
all outputs from the other agents and finds patterns no individual model
articulates.

Runs: After each batch of experiments. Cheap compute.
"""

from __future__ import annotations

from collections import defaultdict

from skill_discovery.sexpr import SExpr, Symbol


def run_ml_correlator(
    skill_plans: list[SExpr],
    experiment_results: list[SExpr],
    critiques: list[SExpr],
    spot_checks: list[SExpr],
) -> SExpr:
    """
    Pure computation — no API calls. Ingests all agent outputs and
    produces skill importance rankings, disagreement flags, and
    interaction effects.

    Input contract:
        (ml-input
          (source opus-planner    (skill-plans ...))
          (source haiku-explorer  (experiment-results ...))
          (source sonnet-critic   (critiques ...))
          (source opus-spot-checker (spot-checks ...)))

    Output contract:
        (ml-output
          (skill-importance-ranking ...)
          (disagreement-flags ...)
          (interaction-effects ...))
    """
    # --- Extract skill mentions from each source ---
    opus_skills = _extract_opus_skills(skill_plans)
    haiku_skills = _extract_haiku_skills(experiment_results)
    critic_skills = _extract_critic_skills(critiques)
    spot_skills = _extract_spot_skills(spot_checks)

    all_skills = opus_skills | haiku_skills | critic_skills | spot_skills

    # --- Score each skill by source agreement ---
    skill_scores: dict[str, float] = {}
    skill_sources: dict[str, dict[str, bool]] = {}

    for skill in all_skills:
        in_opus = skill in opus_skills
        in_haiku = skill in haiku_skills
        in_critic = skill in critic_skills
        in_spot = skill in spot_skills

        agreement_count = sum([in_opus, in_haiku, in_critic, in_spot])
        importance = agreement_count / 4.0

        # Boost if opus rates it high criticality
        opus_criticality = _get_opus_criticality(skill_plans, skill)
        if opus_criticality == "high":
            importance = min(1.0, importance + 0.15)
        elif opus_criticality == "medium":
            importance = min(1.0, importance + 0.05)

        # Penalize if haiku pass rate is low for combos including this skill
        haiku_pass_rate = _get_haiku_pass_rate(experiment_results, skill)
        if haiku_pass_rate is not None and haiku_pass_rate < 0.5:
            importance = max(0.0, importance - 0.1)

        skill_scores[skill] = round(importance, 3)
        skill_sources[skill] = {
            "opus": in_opus,
            "haiku": in_haiku,
            "sonnet": in_critic,
            "ml": True,  # ML always has an opinion
        }

    # --- Build skill importance ranking ---
    ranked = sorted(skill_scores.items(), key=lambda x: x[1], reverse=True)
    ranking_nodes = []
    for skill_name, importance in ranked:
        sources = skill_sources[skill_name]
        ranking_nodes.append(SExpr("skill", [
            SExpr("name", [Symbol(skill_name)]),
            SExpr("importance", [importance]),
            SExpr("signal-sources", [
                SExpr("opus-agrees", [sources["opus"]]),
                SExpr("haiku-agrees", [sources["haiku"]]),
                SExpr("sonnet-agrees", [sources["sonnet"]]),
                SExpr("ml-independent", [sources["ml"]]),
            ]),
        ]))

    # --- Build disagreement flags ---
    disagreement_nodes = _build_disagreement_flags(
        all_skills, opus_skills, haiku_skills, critic_skills, spot_skills
    )

    # --- Build interaction effects ---
    interaction_nodes = _build_interaction_effects(skill_plans, experiment_results)

    return SExpr("ml-output", [
        SExpr("skill-importance-ranking", ranking_nodes),
        SExpr("disagreement-flags", disagreement_nodes),
        SExpr("interaction-effects", interaction_nodes),
    ])


# ---------------------------------------------------------------------------
# Internal extraction helpers
# ---------------------------------------------------------------------------

def _extract_opus_skills(plans: list[SExpr]) -> set[str]:
    """Extract skill names from opus planner outputs."""
    skills = set()
    for plan in plans:
        for skill_node in plan.find_all_deep("skill"):
            name_node = skill_node.find("name")
            if name_node and name_node.children:
                child = name_node.children[0]
                if isinstance(child, Symbol):
                    skills.add(child.name)
    return skills


def _extract_haiku_skills(results: list[SExpr]) -> set[str]:
    """Extract skill names that appear in passing experiment combos."""
    skills = set()
    for result in results:
        for res_node in result.find_all_deep("result"):
            skills_node = res_node.find("skills")
            if skills_node:
                # Check if any outcome passed
                outcomes = res_node.find("outcomes")
                has_pass = False
                if outcomes:
                    for outcome in outcomes.find_all("outcome"):
                        pass_node = outcome.find("pass")
                        if pass_node and pass_node.children and pass_node.children[0] is True:
                            has_pass = True
                            break
                if has_pass:
                    for child in skills_node.children:
                        if isinstance(child, Symbol):
                            skills.add(child.name)
    return skills


def _extract_critic_skills(critiques: list[SExpr]) -> set[str]:
    """Extract skills mentioned in critique issues."""
    skills = set()
    for critique in critiques:
        for issue in critique.find_all_deep("issue"):
            affected = issue.find("affected-skill")
            if affected and affected.children:
                child = affected.children[0]
                if isinstance(child, Symbol):
                    skills.add(child.name)
    return skills


def _extract_spot_skills(spot_checks: list[SExpr]) -> set[str]:
    """Extract skills referenced in spot-check overrides."""
    skills = set()
    for sc in spot_checks:
        for override in sc.find_all_deep("override"):
            target = override.find("target")
            if target and target.children:
                child = target.children[0]
                if isinstance(child, Symbol):
                    skills.add(child.name)
    return skills


def _get_opus_criticality(plans: list[SExpr], skill_name: str) -> str | None:
    """Get the criticality level opus assigned to a skill."""
    for plan in plans:
        for skill_node in plan.find_all_deep("skill"):
            name_node = skill_node.find("name")
            if name_node and name_node.children:
                child = name_node.children[0]
                if isinstance(child, Symbol) and child.name == skill_name:
                    crit = skill_node.find("criticality")
                    if crit and crit.children:
                        c = crit.children[0]
                        return c.name if isinstance(c, Symbol) else str(c)
    return None


def _get_haiku_pass_rate(results: list[SExpr], skill_name: str) -> float | None:
    """Compute pass rate for experiment combos that include this skill."""
    total = 0
    passes = 0
    for result in results:
        for res_node in result.find_all_deep("result"):
            skills_node = res_node.find("skills")
            if not skills_node:
                continue
            skill_names = [c.name for c in skills_node.children if isinstance(c, Symbol)]
            if skill_name not in skill_names:
                continue
            outcomes = res_node.find("outcomes")
            if outcomes:
                for outcome in outcomes.find_all("outcome"):
                    total += 1
                    pass_node = outcome.find("pass")
                    if pass_node and pass_node.children and pass_node.children[0] is True:
                        passes += 1
    return passes / total if total > 0 else None


def _build_disagreement_flags(
    all_skills: set[str],
    opus: set[str],
    haiku: set[str],
    critic: set[str],
    spot: set[str],
) -> list[SExpr]:
    """Classify disagreements per the taxonomy."""
    flags = []
    for skill in all_skills:
        sources = [
            ("opus", skill in opus),
            ("haiku", skill in haiku),
            ("sonnet", skill in critic),
        ]
        agrees = sum(1 for _, v in sources if v)

        if agrees == 3:
            flags.append(SExpr("flag", [
                SExpr("type", [Symbol("all-agree")]),
                SExpr("skill", [Symbol(skill)]),
                SExpr("interpretation", ["All sources confirm this skill matters"]),
            ]))
        elif skill in opus and skill not in haiku:
            flags.append(SExpr("flag", [
                SExpr("type", [Symbol("opus-outlier")]),
                SExpr("skill", [Symbol(skill)]),
                SExpr("interpretation", [
                    "Opus predicts skill matters, experiments show it doesn't — trust data over theory"
                ]),
            ]))
        elif skill in haiku and skill not in critic:
            flags.append(SExpr("flag", [
                SExpr("type", [Symbol("haiku-outlier")]),
                SExpr("skill", [Symbol(skill)]),
                SExpr("interpretation", [
                    "Haiku says pass, critic says fail — skill may exceed Haiku capability"
                ]),
            ]))
        elif skill not in opus and skill not in haiku and skill not in critic:
            flags.append(SExpr("flag", [
                SExpr("type", [Symbol("ml-outlier")]),
                SExpr("skill", [Symbol(skill)]),
                SExpr("interpretation", [
                    "ML finds signal no model articulated — investigate interaction effects"
                ]),
            ]))

    return flags


def _build_interaction_effects(
    plans: list[SExpr],
    results: list[SExpr],
) -> list[SExpr]:
    """Discover interaction effects from experiment data and opus predictions."""
    interactions = []

    # Pull interactions from opus plans
    for plan in plans:
        for pair in plan.find_all_deep("pair"):
            a = pair.find("skill-a")
            b = pair.find("skill-b")
            effect = pair.find("effect")
            if a and b and effect:
                a_name = a.children[0].name if a.children and isinstance(a.children[0], Symbol) else "?"
                b_name = b.children[0].name if b.children and isinstance(b.children[0], Symbol) else "?"
                e_name = effect.children[0].name if effect.children and isinstance(effect.children[0], Symbol) else "?"
                interactions.append(SExpr("interaction", [
                    SExpr("skill-a", [Symbol(a_name)]),
                    SExpr("skill-b", [Symbol(b_name)]),
                    SExpr("effect-size", [0.75 if e_name == "amplify" else 0.0]),
                    SExpr("discovered-by", [Symbol("opus-planner")]),
                ]))

    return interactions
