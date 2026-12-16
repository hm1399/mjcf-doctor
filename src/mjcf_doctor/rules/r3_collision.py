"""R3_ADJACENT_COLLISION: Adjacent-link & static-base collision exclusion."""

from __future__ import annotations

import mujoco

from mjcf_doctor.loader import safe_compile
from mjcf_doctor.rules.base import RuleContext
from mjcf_doctor.types import Change, Finding, FixAction, Severity, TargetEngine

_PENETRATION_THRESHOLD_M = -1e-4


def _canonical_pair(b1: str, b2: str) -> tuple[str, str]:
    return (b1, b2) if b1 <= b2 else (b2, b1)


def _body_name(model: mujoco.MjModel, body_id: int) -> str:
    name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id)
    if name:
        return name
    if body_id == 0:
        return "world"
    return f"body_{body_id}"


def _are_kinematically_adjacent(model: mujoco.MjModel, b1: int, b2: int) -> bool:
    """True if b1 and b2 have tree distance 1, or distance 2 across a zero-DOF fixed body."""
    if b1 == b2:
        return False
    p1 = int(model.body_parentid[b1])
    p2 = int(model.body_parentid[b2])

    # Tree distance 1 (parent-child)
    if p1 == b2 or p2 == b1:
        return True

    # Rigid-body weld-tree adjacency (covers fixed-joint sub-bodies like rotors/brackets
    # welded onto a child or static base via fusestatic="false")
    w1 = int(model.body_weldid[b1])
    w2 = int(model.body_weldid[b2])
    if w1 != w2:
        if w1 != 0 and int(model.body_weldid[int(model.body_parentid[w1])]) == w2:
            return True
        if w2 != 0 and int(model.body_weldid[int(model.body_parentid[w2])]) == w1:
            return True

    # Tree distance 2 across a fixed/zero-DOF intermediate body:
    # Case A: grandparent-grandchild where intermediate parent has 0 joints (body_jntnum == 0)
    if p1 != 0 and int(model.body_parentid[p1]) == b2 and int(model.body_jntnum[p1]) == 0:
        return True
    if p2 != 0 and int(model.body_parentid[p2]) == b1 and int(model.body_jntnum[p2]) == 0:
        return True

    # Case B: siblings under a common parent where one sibling is fixed (0 DOF)
    return bool(p1 == p2 and (int(model.body_jntnum[b1]) == 0 or int(model.body_jntnum[b2]) == 0))


class R3AdjacentCollisionRule:
    """Add explicit <contact><exclude> pairs for static-base & adjacent qpos0 collisions."""

    rule_id: str = "R3_ADJACENT_COLLISION"
    name: str = "Adjacent-Link & Static-Base Collision Exclusion"
    targets: frozenset[TargetEngine] = frozenset({TargetEngine.MUJOCO, TargetEngine.MJWARP})

    def run(self, ctx: RuleContext) -> list[Finding]:
        findings: list[Finding] = []
        spec = ctx.spec

        try:
            model = safe_compile(spec)
        except Exception as exc:
            findings.append(
                Finding(
                    rule_id=self.rule_id,
                    sub_id="R3.0",
                    severity=Severity.WARNING,
                    action=FixAction.SKIPPED,
                    element="contact",
                    message=f"Skipped adjacent collision analysis because model failed compile: {exc}",
                )
            )
            return findings

        existing_excludes: set[tuple[str, str]] = {
            _canonical_pair(ex.bodyname1, ex.bodyname2) for ex in spec.excludes
        }
        # A world weld ID alone says nothing about contact intent. Consider
        # only actual overlaps inside the same named kinematic tree.
        needed: dict[tuple[str, str], tuple[str, str]] = {}
        protected = set()
        for pid in range(model.npair):
            protected.add(
                frozenset(
                    int(model.geom_bodyid[g])
                    for g in (model.pair_geom1[pid], model.pair_geom2[pid])
                )
            )
        apply = ctx.allows(Change.CONTACTS)
        # Trigger 3: Adjacent qpos0 contact penetration via mj_forward
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        for ci in range(int(data.ncon)):
            con = data.contact[ci]
            if float(con.dist) >= _PENETRATION_THRESHOLD_M:
                continue
            g1, g2 = int(con.geom1), int(con.geom2)
            if g1 < 0 or g2 < 0:
                continue
            b1 = int(model.geom_bodyid[g1])
            b2 = int(model.geom_bodyid[g2])
            if (
                0 in (b1, b2)
                or model.body_rootid[b1] != model.body_rootid[b2]
                or frozenset((b1, b2)) in protected
                or not model.body(b1).name
                or not model.body(b2).name
            ):
                continue
            if not _are_kinematically_adjacent(model, b1, b2):
                continue
            n1, n2 = _body_name(model, b1), _body_name(model, b2)
            pair_key = _canonical_pair(n1, n2)
            if pair_key in existing_excludes:
                continue
            needed.setdefault(
                pair_key,
                (
                    "R3.1"
                    if (model.body_parentid[b1] == b2 or model.body_parentid[b2] == b1)
                    and 0 in (model.body_weldid[b1], model.body_weldid[b2])
                    else "R3.3",
                    f"Adjacent bodies ('{n1}', '{n2}') penetrate at qpos0 "
                    f"(dist={float(con.dist):.5f} m).",
                ),
            )

        for (b1, b2), (sub_id, reason) in sorted(needed.items()):
            if apply:
                spec.add_exclude(bodyname1=b1, bodyname2=b2)
            findings.append(
                Finding(
                    rule_id=self.rule_id,
                    sub_id=sub_id,
                    severity=Severity.WARNING,
                    action=FixAction.FIXED if apply else FixAction.WARN,
                    opt_in="--apply contacts",
                    element=f"contact.exclude[{b1},{b2}]",
                    message=reason
                    + (
                        " Excluded this body pair."
                        if apply
                        else " Check whether contact is intentional before excluding this pair."
                    ),
                    before=None,
                    after={"body1": b1, "body2": b2},
                )
            )

        return findings
