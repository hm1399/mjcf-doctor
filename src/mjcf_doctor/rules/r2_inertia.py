"""R2_INERTIA_PD: Inertia validity and optional numerical repair."""

from __future__ import annotations

import math

import mujoco
import numpy as np

from mjcf_doctor.rules.base import RuleContext
from mjcf_doctor.types import Change, Finding, FixAction, Severity, TargetEngine

MIN_MASS = 1e-4
MIN_INERTIA = 1e-6
DEFAULT_DENSITY = 1000.0
_TRI_EPS = 1e-9


def _rotmat_to_quat_wxyz(rot: np.ndarray) -> list[float]:
    """Convert a proper 3x3 rotation matrix (det=+1) to MuJoCo quaternion [w, x, y, z]."""
    q = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(q, rot.reshape(9))
    norm = float(np.linalg.norm(q))
    if norm > 0.0:
        q /= norm
    else:
        q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    # Canonical sign for determinism
    for val in q:
        if abs(val) > 1e-12:
            if val < 0.0:
                q = -q
            break
    return [float(x) for x in q]


def _quat_wxyz_to_rotmat(quat: np.ndarray) -> np.ndarray:
    """Convert MuJoCo quaternion [w, x, y, z] to 3x3 rotation matrix."""
    q = np.asarray(quat, dtype=np.float64).copy()
    norm = float(np.linalg.norm(q))
    if not np.all(np.isfinite(q)) or norm < 1e-12:
        return np.eye(3, dtype=np.float64)
    q /= norm
    mat = np.zeros(9, dtype=np.float64)
    mujoco.mju_quat2Mat(mat, q)
    return mat.reshape(3, 3)


def _estimate_geom_volume(geom: mujoco.MjsGeom) -> float:
    """Estimate geometric volume (m^3) for primitive collision geoms."""
    gtype = geom.type
    s = np.asarray(geom.size, dtype=np.float64)
    if not np.all(np.isfinite(s)):
        return 0.0
    if gtype == mujoco.mjtGeom.mjGEOM_SPHERE:
        r = max(float(s[0]), 0.0)
        return (4.0 / 3.0) * math.pi * (r**3)
    if gtype == mujoco.mjtGeom.mjGEOM_BOX:
        return 8.0 * max(float(s[0]), 0.0) * max(float(s[1]), 0.0) * max(float(s[2]), 0.0)
    if gtype == mujoco.mjtGeom.mjGEOM_CYLINDER:
        r = max(float(s[0]), 0.0)
        h = 2.0 * max(float(s[1]), 0.0)
        return math.pi * (r**2) * h
    if gtype == mujoco.mjtGeom.mjGEOM_CAPSULE:
        r = max(float(s[0]), 0.0)
        h = 2.0 * max(float(s[1]), 0.0)
        return math.pi * (r**2) * h + (4.0 / 3.0) * math.pi * (r**3)
    if gtype == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
        return (
            (4.0 / 3.0)
            * math.pi
            * max(float(s[0]), 0.0)
            * max(float(s[1]), 0.0)
            * max(float(s[2]), 0.0)
        )
    return 0.0


def _estimate_mass_from_geoms(body: mujoco.MjsBody) -> float:
    """Estimate positive mass from attached collision geoms, falling back to MIN_MASS."""
    total_vol = 0.0
    for geom in body.geoms:
        if geom.contype == 0 and geom.conaffinity == 0:
            continue
        total_vol += _estimate_geom_volume(geom)
    est = total_vol * DEFAULT_DENSITY
    if math.isfinite(est) and est >= MIN_MASS:
        return est
    return MIN_MASS


def project_inertia_tensor(tensor: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool]:
    """Project a 3x3 inertia matrix to positive-definite + triangle-inequality valid form.

    Returns (principal_eigvals[3], rotation_matrix_SO3[3,3], was_repaired).
    """
    if not np.all(np.isfinite(tensor)):
        return np.array([MIN_INERTIA, MIN_INERTIA, MIN_INERTIA]), np.eye(3), True

    sym = 0.5 * (tensor + tensor.T)
    eigvals, q_mat = np.linalg.eigh(sym)
    if float(np.linalg.det(q_mat)) < 0.0:
        q_mat[:, 0] = -q_mat[:, 0]

    needs_fix = bool(np.any(eigvals <= 0.0) or (eigvals[0] + eigvals[1] < eigvals[2] * (1 - 1e-12)))
    if not needs_fix:
        return eigvals, q_mat, False

    lam = np.maximum(eigvals, MIN_INERTIA)
    # eigvals from eigh are sorted ascending: lam[0] <= lam[1] <= lam[2]
    if lam[0] + lam[1] < lam[2]:
        delta = (lam[2] - lam[0] - lam[1]) / 3.0 + _TRI_EPS
        l0 = lam[0] + delta
        l1 = lam[1] + delta
        l2 = max(lam[2] - delta, MIN_INERTIA)
        if l0 + l1 < l2:
            floor_val = max(l0, 0.5 * l2 + _TRI_EPS)
            l0 = floor_val
            l1 = max(l1, floor_val)
        lam = np.array([l0, l1, l2], dtype=np.float64)

    return lam, q_mat, True


def _collect_bodies_with_movability(
    worldbody: mujoco.MjsBody,
) -> list[tuple[mujoco.MjsBody, bool]]:
    """Return (body, is_movable) pairs in deterministic pre-order."""
    result: list[tuple[mujoco.MjsBody, bool]] = []

    def _walk(body: mujoco.MjsBody, ancestor_movable: bool) -> None:
        for child in body.bodies:
            movable = ancestor_movable or (len(child.joints) > 0)
            result.append((child, movable))
            _walk(child, movable)

    _walk(worldbody, False)
    return result


class R2InertiaPdRule:
    """Preserve valid inertial data, including small positive values."""

    rule_id: str = "R2_INERTIA_PD"
    name: str = "Inertial validity"
    targets: frozenset[TargetEngine] = frozenset({TargetEngine.MUJOCO, TargetEngine.MJWARP})

    def run(self, ctx: RuleContext) -> list[Finding]:
        findings: list[Finding] = []
        spec = ctx.spec

        for body, is_movable in _collect_bodies_with_movability(spec.worldbody):
            has_full = bool(np.isfinite(body.fullinertia[0]))
            diag = np.asarray(body.inertia, dtype=np.float64)
            mass = float(body.mass)
            has_explicit = bool(
                body.explicitinertial
                or has_full
                or (math.isfinite(mass) and mass != 0.0)
                or (np.all(np.isfinite(diag)) and np.any(diag != 0.0))
            )

            # Skip static bodies without explicit inertial properties
            if not is_movable and not has_explicit:
                continue

            # Movable body with no explicit inertial AND geoms: MuJoCo computes PD inertia from geoms
            if is_movable and not has_explicit and len(body.geoms) > 0:
                continue

            # Reconstruct 3x3 inertia tensor in body frame or principal frame
            if has_full:
                ixx, iyy, izz, ixy, ixz, iyz = [float(v) for v in body.fullinertia]
                tensor = np.array(
                    [
                        [ixx, ixy, ixz],
                        [ixy, iyy, iyz],
                        [ixz, iyz, izz],
                    ],
                    dtype=np.float64,
                )
                base_rot = np.eye(3, dtype=np.float64)
                before_inertia: object = [
                    v if math.isfinite(v) else str(v) for v in body.fullinertia
                ]
            else:
                tensor = np.diag(diag)
                base_rot = _quat_wxyz_to_rotmat(np.asarray(body.iquat, dtype=np.float64))
                before_inertia = [float(v) if math.isfinite(float(v)) else str(v) for v in diag]

            mass_bad = (not math.isfinite(mass)) or (mass <= 0)
            lam, q_mat, inertia_bad = project_inertia_tensor(tensor)

            if not mass_bad and not inertia_bad:
                continue

            new_mass = _estimate_mass_from_geoms(body) if mass_bad else mass
            new_rot = base_rot @ q_mat
            if float(np.linalg.det(new_rot)) < 0.0:
                new_rot[:, 0] = -new_rot[:, 0]
            new_iquat = _rotmat_to_quat_wxyz(new_rot)
            new_diag = [float(x) for x in lam]

            reasons: list[str] = []
            if mass_bad:
                reasons.append(f"invalid mass {mass}")
            if inertia_bad:
                reasons.append("inertia tensor non-PD or violates triangle inequality")

            if (
                not body.joints
                and mass >= 0
                and np.all(np.isfinite(tensor))
                and np.all(tensor == 0)
            ):
                continue
            apply = ctx.allows(Change.INERTIA)
            if apply:
                body.mass = new_mass
                body.fullinertia = [float("nan")] * 6
                body.inertia = new_diag
                body.iquat = new_iquat
                body.explicitinertial = True

            findings.append(
                Finding(
                    rule_id=self.rule_id,
                    sub_id="R2.1",
                    severity=Severity.ERROR if is_movable else Severity.WARNING,
                    action=FixAction.FIXED
                    if apply
                    else (FixAction.ERROR if is_movable else FixAction.WARN),
                    opt_in="--apply inertia",
                    element=f"body.{body.name or '<unnamed>'}",
                    message=(
                        f"Body '{body.name}' inertial invalid ({'; '.join(reasons)}); "
                        + (
                            "applied a numerical estimate."
                            if apply
                            else "review the source mass and inertia before using the estimate."
                        )
                    ),
                    before={
                        "mass": mass if math.isfinite(mass) else str(mass),
                        "inertia": before_inertia,
                    },
                    after={
                        "mass": new_mass,
                        "inertia": new_diag,
                        "iquat": [round(x, 6) for x in new_iquat],
                    },
                )
            )

        return findings
