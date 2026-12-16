"""R4_JOINT_DYNAMICS: Optional joint stabilization for non-free joints."""

from __future__ import annotations

import mujoco

from mjcf_doctor.rules.base import RuleContext
from mjcf_doctor.types import Change, Finding, FixAction, Severity, TargetEngine


class R4JointDynamicsRule:
    """Offer optional stabilization values. Zero armature and damping can be intentional."""

    rule_id: str = "R4_JOINT_DYNAMICS"
    name: str = "Optional joint stabilization"
    targets: frozenset[TargetEngine] = frozenset({TargetEngine.MUJOCO, TargetEngine.MJWARP})

    def run(self, ctx: RuleContext) -> list[Finding]:
        findings: list[Finding] = []
        spec = ctx.spec
        default_armature = float(ctx.config.default_armature)
        default_damping = float(ctx.config.default_damping)

        apply = ctx.allows(Change.DYNAMICS)
        for idx, joint in enumerate(spec.joints):
            if joint.type == mujoco.mjtJoint.mjJNT_FREE:
                continue

            jlabel = joint.name or f"joint_{idx}"
            cur_armature = float(joint.armature)
            cur_damping = float(joint.damping[0])

            need_armature = cur_armature <= 0.0 and default_armature > 0.0
            need_damping = cur_damping <= 0.0 and default_damping > 0.0

            if not need_armature and not need_damping:
                continue

            before_vals: dict[str, float] = {}
            after_vals: dict[str, float] = {}
            parts: list[str] = []

            if need_armature:
                before_vals["armature"] = cur_armature
                after_vals["armature"] = default_armature
                parts.append(f"armature {cur_armature} -> {default_armature}")
                if apply:
                    joint.armature = default_armature

            if need_damping:
                before_vals["damping"] = cur_damping
                after_vals["damping"] = default_damping
                parts.append(f"damping {cur_damping} -> {default_damping}")
                if apply:
                    damp_vec = [float(x) for x in joint.damping]
                    damp_vec[0] = default_damping
                    joint.damping = damp_vec

            findings.append(
                Finding(
                    rule_id=self.rule_id,
                    sub_id="R4.1",
                    severity=Severity.INFO
                    if cur_armature >= 0 and cur_damping >= 0
                    else Severity.WARNING,
                    action=FixAction.FIXED
                    if apply
                    else (
                        FixAction.INFO if cur_armature >= 0 and cur_damping >= 0 else FixAction.WARN
                    ),
                    opt_in="--apply dynamics",
                    element=f"joint.{jlabel}",
                    message=("Applied" if apply else "Optional")
                    + f" stabilization for '{jlabel}' ({', '.join(parts)}). Check against the actuator and transmission.",
                    before=before_vals,
                    after=after_vals,
                )
            )

        return findings
