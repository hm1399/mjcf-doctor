"""Deterministic rule registry and fixed dependency-ordered execution."""

from __future__ import annotations

from mjcf_doctor.rules.base import Rule, RuleContext
from mjcf_doctor.rules.r1_convex_decomp import R1ConvexDecompRule
from mjcf_doctor.rules.r2_inertia import R2InertiaPdRule
from mjcf_doctor.rules.r3_collision import R3AdjacentCollisionRule
from mjcf_doctor.rules.r4_joint_dynamics import R4JointDynamicsRule
from mjcf_doctor.rules.r5_joint_mapping import R5JointMappingRule
from mjcf_doctor.rules.r6_mjwarp_compat import R6MjwarpCompatRule
from mjcf_doctor.types import Finding

# Fixed dependency order per docs/ARCHITECTURE.md: R5 -> R2 -> R1 -> R3 -> R4 -> R6
ALL_RULES: tuple[Rule, ...] = (
    R5JointMappingRule(),
    R2InertiaPdRule(),
    R1ConvexDecompRule(),
    R3AdjacentCollisionRule(),
    R4JointDynamicsRule(),
    R6MjwarpCompatRule(),
)

VALID_RULE_IDS: frozenset[str] = frozenset(r.rule_id for r in ALL_RULES)


def run_rules(ctx: RuleContext) -> list[Finding]:
    """Execute all active rules for ctx.config.target in fixed deterministic order."""
    findings: list[Finding] = []
    for rule in ALL_RULES:
        if rule.rule_id in ctx.config.disabled_rules:
            continue
        if ctx.config.target not in rule.targets:
            continue
        findings.extend(rule.run(ctx))
    return findings


__all__ = ["ALL_RULES", "VALID_RULE_IDS", "Rule", "RuleContext", "run_rules"]
