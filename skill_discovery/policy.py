"""
Disagreement Taxonomy and Policy Engine.

Classifies disagreements between agents and produces the
final skill-selection-policy S-expression.
"""

from __future__ import annotations

from skill_discovery.sexpr import SExpr, Symbol


# ---------------------------------------------------------------------------
# Disagreement taxonomy
# ---------------------------------------------------------------------------

DISAGREEMENT_TYPES = {
    "unanimous-agree": {
        "pattern": "All sources say skill matters",
        "action": "include-skill",
    },
    "ml-outlier": {
        "pattern": "ML finds signal no model articulated",
        "action": "investigate-interaction-effects",
    },
    "haiku-outlier": {
        "pattern": "Haiku says pass, everyone else says fail",
        "action": "skill-exceeds-haiku-capability",
        "note": "Not a skill quality issue — a skill DIFFICULTY issue",
    },
    "opus-outlier": {
        "pattern": "Opus predicts skill matters, experiments show it doesn't",
        "action": "trust-data-over-theory",
        "note": "Opus is theorizing. When theory and data conflict, data wins.",
    },
    "critic-outlier": {
        "pattern": "Sonnet downgrades what Haiku + ML + Opus agree on",
        "action": "review-critic-calibration",
        "note": "Possible over-strictness in critique criteria",
    },
    "thinking-depth-dependent": {
        "pattern": "Skill only surfaces at high thinking budgets",
        "action": "classify-as-tier-2-or-3",
        "note": "Skill is real but requires deep reasoning to recognize",
    },
}


def disagreement_taxonomy_sexpr() -> SExpr:
    """Return the full disagreement taxonomy as an S-expression."""
    type_nodes = []
    for name, info in DISAGREEMENT_TYPES.items():
        children = [
            SExpr("pattern", [info["pattern"]]),
            SExpr("action", [Symbol(info["action"])]),
        ]
        if "note" in info:
            children.append(SExpr("note", [info["note"]]))
        type_nodes.append(SExpr("type", [Symbol(name)] + children))
    return SExpr("disagreement-types", type_nodes)


# ---------------------------------------------------------------------------
# Policy builder
# ---------------------------------------------------------------------------

def build_skill_selection_policy(
    ml_output: SExpr,
    convergence_map: SExpr | None = None,
) -> SExpr:
    """
    Build the final skill-selection-policy from ML-Correlator output
    and optional convergence map (from thinking-mode sweep).

    Policy structure:
        (skill-selection-policy
          (tier-1 (skills ...) (interpretation "Core skills — always include"))
          (tier-2 (skills ...) (interpretation "Important but non-obvious"))
          (tier-3 (skills ...) (interpretation "Edge-case skills — include when budget allows"))
          (disagreement-actions ...)
          (interaction-rules ...))
    """
    ranking = ml_output.find("skill-importance-ranking")
    disagreements = ml_output.find("disagreement-flags")
    interactions = ml_output.find("interaction-effects")

    # Tier skills by importance
    tier1_skills: list[str] = []
    tier2_skills: list[str] = []
    tier3_skills: list[str] = []

    if ranking:
        for skill_node in ranking.find_all("skill"):
            name_node = skill_node.find("name")
            imp_node = skill_node.find("importance")
            if not name_node or not imp_node:
                continue
            name = name_node.children[0].name if name_node.children and isinstance(name_node.children[0], Symbol) else str(name_node.children[0]) if name_node.children else "?"
            importance = imp_node.children[0] if imp_node.children else 0.0

            if isinstance(importance, (int, float)):
                if importance >= 0.7:
                    tier1_skills.append(name)
                elif importance >= 0.4:
                    tier2_skills.append(name)
                else:
                    tier3_skills.append(name)

    # Override tiers with convergence map if available
    if convergence_map:
        t1 = convergence_map.find("tier-1")
        t2 = convergence_map.find("tier-2")
        t3 = convergence_map.find("tier-3")
        if t1:
            skills_node = t1.find("skills-in-all-modes")
            if skills_node:
                for c in skills_node.children:
                    if isinstance(c, Symbol) and c.name not in tier1_skills:
                        tier1_skills.append(c.name)
        if t2:
            skills_node = t2.find("skills-in-thinking-modes-only")
            if skills_node:
                for c in skills_node.children:
                    if isinstance(c, Symbol) and c.name not in tier2_skills:
                        tier2_skills.append(c.name)
        if t3:
            skills_node = t3.find("skills-in-deep-think-only")
            if skills_node:
                for c in skills_node.children:
                    if isinstance(c, Symbol) and c.name not in tier3_skills:
                        tier3_skills.append(c.name)

    # Build disagreement actions
    disagreement_actions = []
    if disagreements:
        for flag in disagreements.children:
            if not isinstance(flag, SExpr):
                continue
            type_node = flag.find("type")
            skill_node = flag.find("skill")
            if not type_node or not skill_node:
                continue
            dtype = type_node.children[0].name if type_node.children and isinstance(type_node.children[0], Symbol) else "unknown"
            if dtype in DISAGREEMENT_TYPES:
                action = DISAGREEMENT_TYPES[dtype]["action"]
                disagreement_actions.append(SExpr("action", [
                    SExpr("disagreement-type", [Symbol(dtype)]),
                    SExpr("skill", skill_node.children[:]),
                    SExpr("prescribed-action", [Symbol(action)]),
                ]))

    # Build interaction rules
    interaction_rules = []
    if interactions:
        for inter in interactions.children:
            if isinstance(inter, SExpr):
                interaction_rules.append(inter)

    return SExpr("skill-selection-policy", [
        SExpr("tier-1", [
            SExpr("skills", [Symbol(s) for s in tier1_skills]),
            SExpr("interpretation", ["Core skills — always include"]),
        ]),
        SExpr("tier-2", [
            SExpr("skills", [Symbol(s) for s in tier2_skills]),
            SExpr("interpretation", ["Important but non-obvious"]),
        ]),
        SExpr("tier-3", [
            SExpr("skills", [Symbol(s) for s in tier3_skills]),
            SExpr("interpretation", ["Edge-case skills — include when budget allows"]),
        ]),
        SExpr("disagreement-actions", disagreement_actions),
        SExpr("interaction-rules", interaction_rules),
    ])


# ---------------------------------------------------------------------------
# Success criteria checker
# ---------------------------------------------------------------------------

def check_success_criteria(
    consecutive_stable: int,
    agreement_ratio: float,
    critic_accuracy: float,
    false_positive_rate: float,
    iteration_cycles: int,
) -> SExpr:
    """
    Evaluate whether the system has met its success criteria.

    Returns an S-expression with pass/fail for each criterion.
    """
    criteria = [
        ("policy-stability", consecutive_stable >= 3,
         f"consecutive stable runs: {consecutive_stable} (threshold: 3)"),
        ("cross-agent-agreement", agreement_ratio >= 0.75,
         f"agreement ratio: {agreement_ratio:.2f} (threshold: 0.75)"),
        ("critic-calibration", critic_accuracy >= 0.90,
         f"critic accuracy: {critic_accuracy:.2f} (threshold: 0.90)"),
        ("false-positive-rate", false_positive_rate <= 0.15,
         f"false positive rate: {false_positive_rate:.2f} (threshold: 0.15)"),
        ("convergence-time", iteration_cycles <= 5,
         f"iteration cycles: {iteration_cycles} (threshold: 5)"),
    ]

    all_pass = all(passed for _, passed, _ in criteria)

    return SExpr("success-criteria-results", [
        SExpr("overall", [Symbol("pass" if all_pass else "fail")]),
        *[
            SExpr("criterion", [
                SExpr("name", [Symbol(name)]),
                SExpr("passed", [passed]),
                SExpr("detail", [detail]),
            ])
            for name, passed, detail in criteria
        ],
    ])
