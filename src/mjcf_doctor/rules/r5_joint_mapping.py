"""R5_JOINT_MAPPING: Free / Ball / Continuous / Limit joint validation & repair."""

from __future__ import annotations

import math

import mujoco
import numpy as np

from mjcf_doctor.rules.base import RuleContext
from mjcf_doctor.types import Change, Finding, FixAction, Severity, TargetEngine

_AXIS_NORM_TOL = 1e-4


def _is_joint_limited(joint: mujoco.MjsJoint, autolimits: bool) -> bool:
    """Return True if a joint is effectively limited."""
    if joint.limited == mujoco.mjtLimited.mjLIMITED_TRUE:
        return True
    if joint.limited == mujoco.mjtLimited.mjLIMITED_FALSE:
        return False
    # mjLIMITED_AUTO: limited if range is non-zero (and autolimits enabled)
    r0, r1 = float(joint.range[0]), float(joint.range[1])
    return autolimits and (r0 != 0.0 or r1 != 0.0)


def _iter_bodies_preorder(root: mujoco.MjsBody) -> list[mujoco.MjsBody]:
    """Return all non-world bodies in deterministic pre-order."""
    result: list[mujoco.MjsBody] = []

    def _walk(body: mujoco.MjsBody) -> None:
        for child in body.bodies:
            result.append(child)
            _walk(child)

    _walk(root)
    return result


def _is_dummy_root(body: mujoco.MjsBody, worldbody: mujoco.MjsBody) -> bool:
    """True if body is a zero-DOF, geomless single-child wrapper directly under worldbody."""
    return (
        body.parent == worldbody
        and not body.explicitinertial
        and not body.mocap
        and len(body.joints) == 0
        and len(body.geoms) == 0
        and len(body.sites) == 0
        and len(body.cameras) == 0
        and len(body.lights) == 0
        and len(body.bodies) == 1
    )


class R5JointMappingRule:
    """Validate and repair free, ball, continuous, axis, and range joint configurations."""

    rule_id: str = "R5_JOINT_MAPPING"
    name: str = "Free / Ball / Continuous / Limit Joint Validation"
    targets: frozenset[TargetEngine] = frozenset({TargetEngine.MUJOCO, TargetEngine.MJWARP})

    def run(self, ctx: RuleContext) -> list[Finding]:
        findings: list[Finding] = []
        spec = ctx.spec
        worldbody = spec.worldbody

        # R5.1: Non-top-level FREE joint (check before per-joint checks so hoisting happens first)
        hoist_targets: list[tuple[str, str]] = []
        for body in _iter_bodies_preorder(worldbody):
            free_joints = [j for j in body.joints if j.type == mujoco.mjtJoint.mjJNT_FREE]
            if not free_joints:
                continue
            parent = body.parent
            if parent is not None and parent != worldbody:
                if parent.name and body.name and _is_dummy_root(parent, worldbody):
                    hoist_targets.append((parent.name, body.name))
                else:
                    findings.append(
                        Finding(
                            rule_id=self.rule_id,
                            sub_id="R5.1",
                            severity=Severity.ERROR,
                            action=FixAction.ERROR,
                            element=f"body.{body.name or '<unnamed>'}",
                            message=(
                                f"FREE joint on body '{body.name}' is nested under non-dummy "
                                f"parent '{parent.name}'; MuJoCo requires free joints on "
                                "top-level bodies directly under worldbody."
                            ),
                            before={"parent": parent.name, "joint": free_joints[0].name},
                            after=None,
                        )
                    )

        for dummy_name, child_name in hoist_targets:
            if ctx.allows(Change.TOPOLOGY):
                # Convert the empty wrapper in place. Re-attaching a copied
                # subtree creates invalid anonymous defaults in MuJoCo 3.17.
                spec.body(dummy_name).to_frame()
                findings.append(
                    Finding(
                        rule_id=self.rule_id,
                        sub_id="R5.1",
                        severity=Severity.ERROR,
                        action=FixAction.FIXED,
                        element=f"body.{child_name}",
                        message=(
                            f"Hoisted FREE-joint body '{child_name}' from dummy root "
                            f"'{dummy_name}' directly under worldbody."
                        ),
                        before={"parent": dummy_name},
                        after={"parent": "world"},
                    )
                )
            else:
                findings.append(
                    Finding(
                        rule_id=self.rule_id,
                        sub_id="R5.1",
                        severity=Severity.ERROR,
                        action=FixAction.ERROR,
                        opt_in="--apply topology",
                        element=f"body.{child_name}",
                        message=(
                            f"FREE-joint body '{child_name}' is nested under dummy root "
                            f"'{dummy_name}' and can be hoisted to worldbody."
                        ),
                        before={"parent": dummy_name},
                        after={"parent": "world"},
                    )
                )

        # R5.2: Multiple joints on a FREE-joint body
        for body in _iter_bodies_preorder(worldbody):
            has_free = any(j.type == mujoco.mjtJoint.mjJNT_FREE for j in body.joints)
            if has_free and len(body.joints) > 1:
                jnames = [j.name or f"joint_{i}" for i, j in enumerate(body.joints)]
                findings.append(
                    Finding(
                        rule_id=self.rule_id,
                        sub_id="R5.2",
                        severity=Severity.ERROR,
                        action=FixAction.ERROR,
                        element=f"body.{body.name or '<unnamed>'}",
                        message=(
                            f"Body '{body.name}' combines a FREE joint with additional joints "
                            f"{jnames}; MuJoCo forbids extra joints alongside a free joint."
                        ),
                        before=jnames,
                        after=None,
                    )
                )

        autolimits = bool(spec.compiler.autolimits)
        use_degrees = bool(spec.compiler.degree)

        for idx, joint in enumerate(spec.joints):
            jlabel = joint.name or f"joint_{idx}"
            jtype = joint.type

            # R5.3: Axis validity for HINGE / SLIDE
            if jtype in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE):
                axis = np.asarray(joint.axis, dtype=np.float64)
                if not np.all(np.isfinite(axis)) or float(np.linalg.norm(axis)) == 0.0:
                    findings.append(
                        Finding(
                            rule_id=self.rule_id,
                            sub_id="R5.3",
                            severity=Severity.ERROR,
                            action=FixAction.ERROR,
                            element=f"joint.{jlabel}",
                            message=f"Joint '{jlabel}' has zero or non-finite axis {axis.tolist()}.",
                            before=axis.tolist(),
                            after=None,
                        )
                    )
                else:
                    norm = float(np.linalg.norm(axis))
                    if abs(norm - 1.0) > _AXIS_NORM_TOL:
                        unit_axis = (axis / norm).tolist()
                        before_axis = [round(float(x), 6) for x in axis]
                        after_axis = [round(float(x), 6) for x in unit_axis]
                        if ctx.apply_fixes:
                            joint.axis = unit_axis
                        findings.append(
                            Finding(
                                rule_id=self.rule_id,
                                sub_id="R5.3",
                                severity=Severity.WARNING,
                                action=FixAction.FIXED if ctx.apply_fixes else FixAction.WARN,
                                element=f"joint.{jlabel}",
                                message=(
                                    f"Joint '{jlabel}' axis norm was {norm:.6f}; "
                                    + (
                                        "normalized to a unit vector."
                                        if ctx.apply_fixes
                                        else "can be normalized to a unit vector."
                                    )
                                ),
                                before=before_axis,
                                after=after_axis,
                            )
                        )

            # R5.4: Continuous URDF joint must remain unlimited
            if jlabel in ctx.loaded.urdf_continuous_joints:
                if _is_joint_limited(joint, autolimits):
                    before_lim = str(joint.limited)
                    if ctx.apply_fixes:
                        joint.limited = mujoco.mjtLimited.mjLIMITED_FALSE
                    findings.append(
                        Finding(
                            rule_id=self.rule_id,
                            sub_id="R5.4",
                            severity=Severity.WARNING,
                            action=FixAction.FIXED if ctx.apply_fixes else FixAction.WARN,
                            element=f"joint.{jlabel}",
                            message=(f"URDF continuous joint '{jlabel}' must have limited=false."),
                            before=before_lim,
                            after="mjLIMITED_FALSE",
                        )
                    )
                continue

            # R5.4: Joint limits validation
            bounds = ctx.loaded.urdf_limits.get(jlabel)
            if bounds is not None and (bounds[0] is None or bounds[1] is None):
                findings.append(
                    Finding(
                        self.rule_id,
                        "R5.4",
                        Severity.ERROR,
                        FixAction.ERROR,
                        f"joint.{jlabel}",
                        "Bounded URDF joint lacks a lower or upper limit. Supply both bounds.",
                        list(bounds),
                    )
                )
                continue
            if bounds is None and not _is_joint_limited(joint, autolimits):
                continue

            r0, r1 = float(joint.range[0]), float(joint.range[1])
            if bounds is not None and (
                bounds[0] >= bounds[1] or not all(map(math.isfinite, bounds))
            ):
                r0, r1 = bounds
            if not (math.isfinite(r0) and math.isfinite(r1)):
                findings.append(
                    Finding(
                        rule_id=self.rule_id,
                        sub_id="R5.4",
                        severity=Severity.ERROR,
                        action=FixAction.ERROR,
                        element=f"joint.{jlabel}",
                        message=f"Joint '{jlabel}' has non-finite range [{r0}, {r1}].",
                        before=[r0, r1],
                        after=None,
                    )
                )
                continue

            if jtype in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE):
                if r0 > r1:
                    approved = ctx.allows(Change.LIMITS)
                    if approved:
                        joint.range = [r1, r0]
                        joint.limited = mujoco.mjtLimited.mjLIMITED_TRUE
                        ctx.loaded.urdf_limits.pop(jlabel, None)
                    findings.append(
                        Finding(
                            rule_id=self.rule_id,
                            sub_id="R5.4",
                            severity=Severity.ERROR,
                            action=FixAction.FIXED if approved else FixAction.ERROR,
                            element=f"joint.{jlabel}",
                            opt_in="--apply limits",
                            message=(
                                f"Inverted range [{r0}, {r1}]. "
                                + ("Restored" if approved else "Review and enable")
                                + f" limits [{r1}, {r0}]."
                            ),
                            before=[r0, r1],
                            after=[r1, r0],
                        )
                    )
                elif r0 == r1:
                    findings.append(
                        Finding(
                            rule_id=self.rule_id,
                            sub_id="R5.4",
                            severity=Severity.ERROR,
                            action=FixAction.ERROR,
                            element=f"joint.{jlabel}",
                            message=(
                                f"Joint '{jlabel}' has degenerate equal limits [{r0}, {r1}] "
                                "on a bounded joint."
                            ),
                            before=[r0, r1],
                            after=None,
                        )
                    )
            elif jtype == mujoco.mjtJoint.mjJNT_BALL:
                r0_rad = math.radians(r0) if use_degrees else r0
                r1_rad = math.radians(r1) if use_degrees else r1
                if r0_rad != 0.0 or r1_rad <= 0.0:
                    findings.append(
                        Finding(
                            rule_id=self.rule_id,
                            sub_id="R5.4",
                            severity=Severity.ERROR,
                            action=FixAction.ERROR,
                            element=f"joint.{jlabel}",
                            message=(
                                f"BALL joint '{jlabel}' range [{r0}, {r1}] must satisfy "
                                "range[0] = 0 and range[1] > 0."
                            ),
                            before=[r0, r1],
                            after=None,
                        )
                    )
                elif r1_rad > math.pi + 1e-6:
                    findings.append(
                        Finding(
                            rule_id=self.rule_id,
                            sub_id="R5.4",
                            severity=Severity.WARNING,
                            action=FixAction.WARN,
                            element=f"joint.{jlabel}",
                            message=(
                                f"BALL joint '{jlabel}' upper limit {r1_rad:.4f} rad exceeds pi."
                            ),
                            before=[r0, r1],
                            after=None,
                        )
                    )

        return findings
