"""Headless MuJoCo physics smoke test cases (S1-S5) per docs/ARCHITECTURE.md."""

from __future__ import annotations

import contextlib
import math
import sys
import time
import warnings

import mujoco
import numpy as np

from mjcf_doctor.loader import safe_compile
from mjcf_doctor.types import SmokeCaseResult

CORE_CASE_ORDER: tuple[str, ...] = (
    "S1_COMPILE_LOAD",
    "S2_ZERO_GRAVITY",
    "S3_RESTING_5S",
    "S4_JOINT_SWEEP",
)

CASE_ORDER: tuple[str, ...] = (
    *CORE_CASE_ORDER,
    "S5_MJWARP_LOAD",
)

CASE_ALIASES: dict[str, str] = {
    "S1": "S1_COMPILE_LOAD",
    "S2": "S2_ZERO_GRAVITY",
    "S3": "S3_RESTING_5S",
    "S4": "S4_JOINT_SWEEP",
    "S5": "S5_MJWARP_LOAD",
    "S1_COMPILE_LOAD": "S1_COMPILE_LOAD",
    "S2_ZERO_GRAVITY": "S2_ZERO_GRAVITY",
    "S3_RESTING_5S": "S3_RESTING_5S",
    "S4_JOINT_SWEEP": "S4_JOINT_SWEEP",
    "S5_MJWARP_LOAD": "S5_MJWARP_LOAD",
}


def _all_finite_state(data: mujoco.MjData, include_forces: bool = False) -> bool:
    arrays = [data.qpos, data.qvel, data.qacc, data.xpos]
    if include_forces:
        arrays.extend([data.cinert, data.cfrc_ext])
    # mj_step can reset an unstable state to finite values.
    return not any(data.warning.number) and all(bool(np.all(np.isfinite(arr))) for arr in arrays)


def _max_penetration(data: mujoco.MjData) -> float:
    ncon = int(data.ncon)
    if ncon <= 0:
        return 0.0
    max_pen = 0.0
    for i in range(ncon):
        dist = float(data.contact[i].dist)
        if dist < 0.0 and -dist > max_pen:
            max_pen = -dist
    return max_pen


_HOME_KEY_NAMES = frozenset({"home", "default", "init", "stand", "neutral"})


def _make_neutral_qpos(model: mujoco.MjModel) -> np.ndarray:
    """Return model home keyframe (if declared) or qpos0, with limited 1-DOF joints clamped."""
    q_init = model.qpos0.copy()
    for kid in range(int(model.nkey)):
        kname = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_KEY, kid) or "").strip().lower()
        if kname in _HOME_KEY_NAMES:
            q_init = model.key_qpos[kid].copy()
            break
    for jid in range(model.njnt):
        jtype = int(model.jnt_type[jid])
        if jtype not in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)):
            continue
        if not bool(model.jnt_limited[jid]):
            continue
        r0, r1 = float(model.jnt_range[jid, 0]), float(model.jnt_range[jid, 1])
        if r1 > r0:
            adr = int(model.jnt_qposadr[jid])
            if q_init[adr] < r0 or q_init[adr] > r1:
                q_init[adr] = float(np.clip(q_init[adr], r0, r1))
    return q_init


def _max_qpos_drift(model: mujoco.MjModel, qpos: np.ndarray, ref_qpos: np.ndarray) -> float:
    """Compute max qpos drift vs ref_qpos, accounting for quaternion sign equivalence."""
    if model.nq == 0:
        return 0.0
    q0 = ref_qpos
    max_drift = 0.0
    for jid in range(model.njnt):
        adr = int(model.jnt_qposadr[jid])
        jtype = int(model.jnt_type[jid])
        if jtype in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)):
            d = abs(float(qpos[adr] - q0[adr]))
            if d > max_drift:
                max_drift = d
        elif jtype == int(mujoco.mjtJoint.mjJNT_BALL):
            v = qpos[adr : adr + 4]
            v0 = q0[adr : adr + 4]
            d = min(float(np.max(np.abs(v - v0))), float(np.max(np.abs(v + v0))))
            if d > max_drift:
                max_drift = d
        elif jtype == int(mujoco.mjtJoint.mjJNT_FREE):
            dp = float(np.max(np.abs(qpos[adr : adr + 3] - q0[adr : adr + 3])))
            vq = qpos[adr + 3 : adr + 7]
            vq0 = q0[adr + 3 : adr + 7]
            dq = min(float(np.max(np.abs(vq - vq0))), float(np.max(np.abs(vq + vq0))))
            d = max(dp, dq)
            if d > max_drift:
                max_drift = d
    return max_drift


def _compute_min_aabb_z(model: mujoco.MjModel, data: mujoco.MjData) -> float:
    """Compute minimum world-frame z across all non-plane geoms using geom_aabb."""
    min_z = float("inf")
    for gid in range(model.ngeom):
        if int(model.geom_type[gid]) == int(mujoco.mjtGeom.mjGEOM_PLANE):
            continue
        if model.geom_contype[gid] == 0 and model.geom_conaffinity[gid] == 0:
            continue
        pos = data.geom_xpos[gid]
        mat = data.geom_xmat[gid].reshape(3, 3)
        center_local = model.geom_aabb[gid, :3]
        half_local = model.geom_aabb[gid, 3:6]
        if np.all(np.isfinite(half_local)) and float(np.max(half_local)) > 0.0:
            world_center = pos + mat @ center_local
            z_extent = float(np.sum(np.abs(mat[2, :]) * half_local))
            cand = float(world_center[2] - z_extent)
        else:
            rbound = (
                float(model.geom_rbound[gid])
                if math.isfinite(float(model.geom_rbound[gid]))
                else 0.0
            )
            cand = float(pos[2] - rbound)
        if math.isfinite(cand) and cand < min_z:
            min_z = cand
    if not math.isfinite(min_z):
        return 0.0
    return min_z


def _has_free_joint(model: mujoco.MjModel) -> bool:
    return any(int(model.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE) for j in range(model.njnt))


def _has_plane_geom(model: mujoco.MjModel) -> bool:
    return any(
        int(model.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_PLANE)
        and (model.geom_contype[g] or model.geom_conaffinity[g])
        for g in range(model.ngeom)
    )


def run_s1_compile_load(spec: mujoco.MjSpec) -> tuple[SmokeCaseResult, mujoco.MjModel | None]:
    """S1_COMPILE_LOAD: safe_compile(spec) -> MjData -> mj_forward, check finite state."""
    t0 = time.perf_counter()
    try:
        model = safe_compile(spec)
    except Exception as exc:
        return (
            SmokeCaseResult(
                case_id="S1_COMPILE_LOAD",
                name="Compile & Load",
                passed=False,
                duration_s=round(time.perf_counter() - t0, 4),
                reason=f"Compile failed: {exc}",
            ),
            None,
        )

    try:
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
    except Exception as exc:
        return (
            SmokeCaseResult(
                case_id="S1_COMPILE_LOAD",
                name="Compile & Load",
                passed=False,
                duration_s=round(time.perf_counter() - t0, 4),
                reason=f"mj_forward failed: {exc}",
            ),
            model,
        )

    finite = _all_finite_state(data, include_forces=True)
    ncon_t0 = int(data.ncon)
    max_pen_t0 = _max_penetration(data)
    metrics = {
        "nbody": int(model.nbody),
        "njnt": int(model.njnt),
        "nv": int(model.nv),
        "ngeom": int(model.ngeom),
        "ncon_t0": ncon_t0,
        "max_penetration_t0_m": round(max_pen_t0, 6),
    }
    return (
        SmokeCaseResult(
            case_id="S1_COMPILE_LOAD",
            name="Compile & Load",
            passed=finite,
            duration_s=round(time.perf_counter() - t0, 4),
            reason="" if finite else "Nonfinite state or engine warning after initial mj_forward.",
            metrics=metrics,
        ),
        model,
    )


def _step_count(duration: float, dt: float) -> int:
    steps = math.ceil(duration / dt)
    if steps > 250_000:
        raise ValueError(
            f"{duration:g} s needs {steps} steps. Refusing to silently shorten the test."
        )
    return steps


def run_s2_zero_gravity(spec: mujoco.MjSpec) -> SmokeCaseResult:
    """S2_ZERO_GRAVITY: 1.0 s zero-gravity drift & stability check."""
    t0 = time.perf_counter()
    work_spec = spec.copy()
    work_spec.option.gravity = [0.0, 0.0, 0.0]
    work_spec.option.disableflags = int(work_spec.option.disableflags) | int(
        mujoco.mjtDisableBit.mjDSBL_ACTUATION
    )
    dt = min(float(work_spec.option.timestep), 0.002)
    if dt <= 0.0 or not math.isfinite(dt):
        dt = 0.002
    work_spec.option.timestep = dt
    steps = _step_count(1.0, dt)

    model = work_spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)
    q_init = _make_neutral_qpos(model)
    data.qpos[:] = q_init
    if model.nu > 0:
        data.ctrl[:] = 0.0
    mujoco.mj_forward(model, data)

    max_qvel = 0.0
    max_qacc = 0.0
    max_drift = 0.0
    max_pen = _max_penetration(data)
    blowup_step: int | None = None

    for step in range(steps):
        mujoco.mj_step(model, data)
        if not _all_finite_state(data):
            blowup_step = step + 1
            break
        if model.nv > 0:
            qv = float(np.max(np.abs(data.qvel)))
            qa = float(np.max(np.abs(data.qacc)))
            if qv > max_qvel:
                max_qvel = qv
            if qa > max_qacc:
                max_qacc = qa
        drift = _max_qpos_drift(model, data.qpos, q_init)
        if drift > max_drift:
            max_drift = drift
        pen = _max_penetration(data)
        if pen > max_pen:
            max_pen = pen

    reasons: list[str] = []
    if blowup_step is not None:
        reasons.append(f"Nonfinite state or engine warning detected at step {blowup_step}")
    if max_qvel > 1.0:
        reasons.append(f"max_abs_qvel={max_qvel:.4f} > 1.0")
    if max_qacc > 1e3:
        reasons.append(f"max_abs_qacc={max_qacc:.2f} > 1000")
    if max_drift > 0.05:
        reasons.append(f"max_qpos_drift={max_drift:.4f} > 0.05")
    if max_pen > 0.02:
        reasons.append(f"max_penetration_m={max_pen:.5f} > 0.02")

    return SmokeCaseResult(
        case_id="S2_ZERO_GRAVITY",
        name="Zero-Gravity Stability",
        passed=len(reasons) == 0,
        duration_s=round(time.perf_counter() - t0, 4),
        reason="; ".join(reasons),
        metrics={
            "steps": steps,
            "simulated_s": float(data.time),
            "dt": dt,
            "blowup_step": blowup_step,
            "max_abs_qvel": round(max_qvel, 6),
            "max_abs_qacc": round(max_qacc, 4),
            "max_qpos_drift": round(max_drift, 6),
            "max_penetration_m": round(max_pen, 6),
        },
    )


def run_s3_resting_5s(spec: mujoco.MjSpec) -> SmokeCaseResult:
    """S3_RESTING_5S: 5.0 s gravity resting stability with temporary synthetic floor if needed."""
    t0 = time.perf_counter()
    work_spec = spec.copy()
    work_spec.option.gravity = [0.0, 0.0, -9.81]
    work_spec.option.disableflags = int(work_spec.option.disableflags) & ~int(
        mujoco.mjtDisableBit.mjDSBL_GRAVITY
    )
    work_spec.option.disableflags = int(work_spec.option.disableflags) | int(
        mujoco.mjtDisableBit.mjDSBL_ACTUATION
    )
    dt = min(float(work_spec.option.timestep), 0.002)
    if dt <= 0.0 or not math.isfinite(dt):
        dt = 0.002
    work_spec.option.timestep = dt
    steps = _step_count(5.0, dt)
    end_window_start = max(0, steps - round(0.5 / dt))

    probe_model = work_spec.copy().compile()
    synthetic_floor_z: float | None = None
    if _has_free_joint(probe_model) and not _has_plane_geom(probe_model):
        probe_data = mujoco.MjData(probe_model)
        probe_data.qpos[:] = _make_neutral_qpos(probe_model)
        mujoco.mj_forward(probe_model, probe_data)
        synthetic_floor_z = _compute_min_aabb_z(probe_model, probe_data) - 0.002
        floor_geom = work_spec.worldbody.add_geom(
            name="__mjcf_doctor_synthetic_floor__",
            type=mujoco.mjtGeom.mjGEOM_PLANE,
            pos=[0.0, 0.0, synthetic_floor_z],
            size=[0.0, 0.0, 0.05],
        )
        floor_geom.contype = 1
        floor_geom.conaffinity = 1

    model = work_spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)
    data.qpos[:] = _make_neutral_qpos(model)
    if model.nu > 0:
        data.ctrl[:] = 0.0
    mujoco.mj_forward(model, data)

    initial_pen = _max_penetration(data)
    init_xpos = data.xpos.copy()
    prev_xpos = data.xpos.copy()

    peak_qvel = 0.0
    peak_linvel = 0.0
    max_disp = 0.0
    end_window_pen = 0.0
    end_window_linvel = 0.0
    blowup_step: int | None = None

    for step in range(steps):
        mujoco.mj_step(model, data)
        if not _all_finite_state(data):
            blowup_step = step + 1
            break

        if model.nv > 0:
            qv = float(np.max(np.abs(data.qvel)))
            if qv > peak_qvel:
                peak_qvel = qv

        if model.nbody > 1:
            linvels = np.linalg.norm(data.xpos[1:] - prev_xpos[1:], axis=1) / dt
            lv = float(np.max(linvels))
            if lv > peak_linvel:
                peak_linvel = lv
            if step >= end_window_start:
                end_window_linvel = max(end_window_linvel, lv)
            disps = np.linalg.norm(data.xpos[1:] - init_xpos[1:], axis=1)
            disp = float(np.max(disps))
            if disp > max_disp:
                max_disp = disp
            prev_xpos = data.xpos.copy()

        if step >= end_window_start:
            pen = _max_penetration(data)
            if pen > end_window_pen:
                end_window_pen = pen

    reasons: list[str] = []
    if blowup_step is not None:
        reasons.append(f"Nonfinite state or engine warning at step {blowup_step}")
    if peak_qvel > 100.0:
        reasons.append(f"peak_abs_qvel={peak_qvel:.2f} > 100.0")
    if peak_linvel > 20.0:
        reasons.append(f"peak_body_linvel_mps={peak_linvel:.2f} > 20.0")
    if max_disp > 10.0:
        reasons.append(f"max_body_displacement_m={max_disp:.2f} > 10.0")
    if end_window_pen > 0.03:
        reasons.append(f"end_window_max_penetration_m={end_window_pen:.5f} > 0.03")

    return SmokeCaseResult(
        case_id="S3_RESTING_5S",
        name="5-Second Resting Stability",
        passed=len(reasons) == 0,
        duration_s=round(time.perf_counter() - t0, 4),
        reason="; ".join(reasons),
        metrics={
            "steps": steps,
            "simulated_s": float(data.time),
            "dt": dt,
            "initial_penetration_m": round(initial_pen, 7),
            "synthetic_floor_z": round(synthetic_floor_z, 5)
            if synthetic_floor_z is not None
            else None,
            "blowup_step": blowup_step,
            "peak_abs_qvel": round(peak_qvel, 4),
            "peak_body_linvel_mps": round(peak_linvel, 4),
            "max_body_displacement_m": round(max_disp, 4),
            "end_window_max_penetration_m": round(end_window_pen, 6),
            "end_window_peak_body_linvel_mps": round(end_window_linvel, 6),
        },
    )


def _sweep_poses_1d(lo: float, hi: float, n_total: int = 20) -> list[float]:
    """Generate 20 poses covering mid -> lo -> hi -> mid."""
    mid = 0.5 * (lo + hi)
    seg1 = np.linspace(mid, lo, 6, endpoint=False)
    seg2 = np.linspace(lo, hi, 9, endpoint=False)
    seg3 = np.linspace(hi, mid, max(2, n_total - len(seg1) - len(seg2)))
    return [float(x) for x in np.concatenate([seg1, seg2, seg3])]


def _contact_classes(model: mujoco.MjModel, data: mujoco.MjData) -> tuple[bool, bool]:
    internal = external = False
    for i in range(data.ncon):
        con = data.contact[i]
        if con.dist >= -1e-4 or min(con.geom1, con.geom2) < 0:
            continue
        a, b = model.geom_bodyid[con.geom1], model.geom_bodyid[con.geom2]
        if a and b and model.body_rootid[a] == model.body_rootid[b]:
            internal = True
        else:
            external = True
    return internal, external


def _observed_pairs(model: mujoco.MjModel, data: mujoco.MjData) -> list[dict]:
    """Describe all rigid contact pairs at one sample without inferring causality."""
    pairs = {}
    for c in data.contact:
        a, b = sorted((int(c.geom1), int(c.geom2)))
        if a < 0:
            continue
        if (a, b) in pairs and float(c.dist) >= pairs[a, b]["distance_m"]:
            continue
        bodies = [int(model.geom_bodyid[g]) for g in (a, b)]
        left, right = bodies
        internal = bool(left and right and model.body_rootid[left] == model.body_rootid[right])
        pairs[a, b] = {
            "geoms": [model.geom(g).name or f"geom_{g}" for g in (a, b)],
            "bodies": [model.body(i).name or f"body_{i}" for i in bodies],
            "kind": "self" if internal else "environment",
            "distance_m": float(c.dist),
        }
    return [pairs[k] for k in sorted(pairs)]


def run_s4_joint_sweep(spec: mujoco.MjSpec) -> SmokeCaseResult:
    """S4_JOINT_SWEEP: Sweep every non-free joint across its range in zero gravity."""
    t0 = time.perf_counter()
    work_spec = spec.copy()
    work_spec.option.gravity = [0.0, 0.0, 0.0]
    work_spec.option.disableflags = int(work_spec.option.disableflags) | int(
        mujoco.mjtDisableBit.mjDSBL_ACTUATION
    )
    dt = min(float(work_spec.option.timestep), 0.002)
    if dt <= 0.0 or not math.isfinite(dt):
        dt = 0.002
    work_spec.option.timestep = dt

    model = work_spec.compile()
    data = mujoco.MjData(model)
    q_init = _make_neutral_qpos(model)

    max_qacc = 0.0
    max_contact_qacc = 0.0
    peak_source = None
    peak_pose = None
    peak_event = {}
    max_linear = max_angular = 0.0
    joint_types = model.jnt_type[model.dof_jntid]
    dof_indices = np.arange(model.nv) - model.jnt_dofadr[model.dof_jntid]
    linear = (joint_types == mujoco.mjtJoint.mjJNT_SLIDE) | (
        (joint_types == mujoco.mjtJoint.mjJNT_FREE) & (dof_indices < 3)
    )

    def measure_acceleration(swept: str, pose: object, sample: int) -> None:
        nonlocal \
            peak_source, \
            peak_pose, \
            max_qacc, \
            max_contact_qacc, \
            peak_event, \
            max_linear, \
            max_angular
        if not model.nv:
            return
        acc = np.abs(data.qacc)
        top = int(np.argmax(acc))
        qa = float(acc[top])
        max_linear = max(max_linear, float(np.max(acc[linear], initial=0.0)))
        max_angular = max(max_angular, float(np.max(acc[~linear], initial=0.0)))
        if data.ncon:
            max_contact_qacc = max(max_contact_qacc, qa)
        if qa > max_qacc:
            max_qacc = qa
            peak_source = swept
            peak_pose = pose
            jid = int(model.dof_jntid[top])
            peak_event = {
                "joint": model.joint(jid).name or f"joint_{jid}",
                "joint_dof_index": int(dof_indices[top]),
                "unit": "m/s^2" if linear[top] else "rad/s^2",
                "sample": sample,
                "contact_pairs": _observed_pairs(model, data),
            }

    environment_contact_joints = []
    peak_linvel = 0.0
    blowup_joint: str | None = None
    self_contact_joints: list[str] = []
    swept_joints = 0

    for jid in range(model.njnt):
        jtype = int(model.jnt_type[jid])
        if jtype == int(mujoco.mjtJoint.mjJNT_FREE):
            continue

        swept_joints += 1
        jname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid) or f"joint_{jid}"
        qadr = int(model.jnt_qposadr[jid])
        limited = bool(model.jnt_limited[jid])
        r0, r1 = float(model.jnt_range[jid, 0]), float(model.jnt_range[jid, 1])

        poses: list[tuple[str, object]] = []
        if jtype == int(mujoco.mjtJoint.mjJNT_HINGE):
            lo, hi = (r0, r1) if limited and r1 > r0 else (-math.pi, math.pi)
            poses = [("scalar", v) for v in _sweep_poses_1d(lo, hi)]
        elif jtype == int(mujoco.mjtJoint.mjJNT_SLIDE):
            lo, hi = (r0, r1) if limited and r1 > r0 else (-0.5, 0.5)
            poses = [("scalar", v) for v in _sweep_poses_1d(lo, hi)]
        elif jtype == int(mujoco.mjtJoint.mjJNT_BALL):
            max_ang = min(0.5, r1) if limited and r1 > 0.0 else 0.5
            for axis in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)):
                for sign in (-1.0, 1.0):
                    ang = sign * max_ang
                    half = 0.5 * ang
                    s = math.sin(half)
                    quat = [math.cos(half), axis[0] * s, axis[1] * s, axis[2] * s]
                    poses.append(("quat", quat))

        joint_had_contact = False
        had_environment = False
        for kind, val in poses:
            mujoco.mj_resetData(model, data)
            data.qpos[:] = q_init
            if model.nu > 0:
                data.ctrl[:] = 0.0
            if kind == "scalar":
                data.qpos[qadr] = float(val)  # type: ignore[arg-type]
            else:
                data.qpos[qadr : qadr + 4] = val
            mujoco.mj_forward(model, data)
            if not _all_finite_state(data):
                blowup_joint = jname
                break
            inside, external = _contact_classes(model, data)
            joint_had_contact |= inside
            had_environment |= external
            measure_acceleration(jname, val, 0)
            prev_xpos = data.xpos.copy()
            for sample in range(1, 6):
                mujoco.mj_step(model, data)
                if not _all_finite_state(data):
                    blowup_joint = jname
                    break
                measure_acceleration(jname, val, sample)
                if model.nbody > 1:
                    lv = float(np.max(np.linalg.norm(data.xpos[1:] - prev_xpos[1:], axis=1) / dt))
                    if lv > peak_linvel:
                        peak_linvel = lv
                    prev_xpos = data.xpos.copy()
                inside, external = _contact_classes(model, data)
                joint_had_contact |= inside
                had_environment |= external
            if blowup_joint is not None:
                break

        if had_environment:
            environment_contact_joints.append(jname)
        if joint_had_contact:
            self_contact_joints.append(jname)
        if blowup_joint is not None:
            break

    reasons: list[str] = []
    if not swept_joints:
        return SmokeCaseResult(
            case_id="S4_JOINT_SWEEP",
            name="Joint sweep",
            passed=False,
            skipped=True,
            duration_s=round(time.perf_counter() - t0, 4),
            reason="No non-free joints to sweep.",
            metrics={"optional": True, "swept_joints": 0},
        )
    if blowup_joint is not None:
        reasons.append(
            f"Nonfinite state or engine warning detected while sweeping joint '{blowup_joint}'"
        )
    if max_qacc > 5e3:
        reasons.append(
            f"max_abs_qacc={max_qacc:.2f} > 5000 at {peak_event['joint']} ({peak_event['unit']}) while sweeping {peak_source} at {peak_pose}"
        )
    if peak_linvel > 20.0:
        reasons.append(f"peak_body_linvel_mps={peak_linvel:.2f} > 20.0")

    warnings: list[str] = []
    if self_contact_joints:
        warnings.append(
            f"Self-contact penetration observed during sweep on joints: {self_contact_joints}"
        )

    return SmokeCaseResult(
        case_id="S4_JOINT_SWEEP",
        name="Joint sweep",
        passed=len(reasons) == 0,
        duration_s=round(time.perf_counter() - t0, 4),
        reason="; ".join(reasons),
        metrics={
            "swept_joints": swept_joints,
            "blowup_joint": blowup_joint,
            "max_abs_qacc": round(max_qacc, 4),
            "max_contact_qacc": round(max_contact_qacc, 4),
            "peak_swept_joint": peak_source,
            "peak_acceleration": peak_event or None,
            "max_linear_acceleration_mps2": round(max_linear, 4),
            "max_angular_acceleration_radps2": round(max_angular, 4),
            "peak_pose": peak_pose,
            "environment_contact_joints": environment_contact_joints,
            "peak_body_linvel_mps": round(peak_linvel, 4),
            "self_contact_joints": self_contact_joints,
        },
        warnings=warnings,
    )


@contextlib.contextmanager
def _quiet_warp(wp):
    """Hide kernel build progress during a probe and restore the caller's settings."""
    config = getattr(wp, "config", None)
    if hasattr(config, "log_level") and hasattr(wp, "LOG_WARNING"):
        key, value = "log_level", max(config.log_level, wp.LOG_WARNING)
    elif hasattr(config, "quiet"):
        key, value = "quiet", True
    else:
        yield
        return
    previous = getattr(config, key)
    try:
        setattr(config, key, value)
        yield
    finally:
        setattr(config, key, previous)


def run_s5_mjwarp_load(
    spec: mujoco.MjSpec, *, steps: int = 0, required: bool = False
) -> SmokeCaseResult:
    """Probe the CPU loader. A step check must be explicitly requested."""
    t0 = time.perf_counter()
    metrics = {
        "mjwarp_available": False,
        "device": "cpu",
        "requested_steps": steps,
        "completed_steps": 0,
        "loaded": False,
        "optional": not (required or steps),
    }

    notices = []

    def result(passed: bool, reason: str = "", skipped: bool = False) -> SmokeCaseResult:
        return SmokeCaseResult(
            "S5_MJWARP_LOAD",
            "MuJoCo Warp CPU steps" if steps else "MuJoCo Warp CPU load",
            passed,
            skipped,
            round(time.perf_counter() - t0, 4),
            reason,
            metrics,
            warnings=[str(w.message) for w in notices],
        )

    try:
        with contextlib.redirect_stdout(sys.stderr):
            import mujoco_warp
            import warp as wp
    except ModuleNotFoundError as exc:
        if exc.name in {"warp", "mujoco_warp"}:
            return result(False, f"{exc.name} not installed. Warp not verified.", True)
        return result(False, f"Broken Warp installation: {exc}")
    except Exception as exc:
        return result(False, f"Warp import failed: {exc}")
    metrics.update(
        mjwarp_available=True,
        mjwarp_version=getattr(mujoco_warp, "__version__", "unknown"),
        warp_version=getattr(wp, "__version__", "unknown"),
    )
    phase = "initialization"
    try:
        model = safe_compile(spec)
        with (
            contextlib.redirect_stdout(sys.stderr),
            _quiet_warp(wp),
            warnings.catch_warnings(record=True) as notices,
        ):
            warnings.simplefilter("always", UserWarning)
            wp.init()
            with wp.ScopedDevice("cpu"):
                phase = "put_model"
                backend = mujoco_warp.put_model(model)
                metrics["loaded"] = True
                if steps:
                    phase = "make_data"
                    data = mujoco_warp.make_data(model, nworld=1, nconmax=256, njmax=1500)
                    phase = "step"
                    for i in range(steps):
                        mujoco_warp.step(backend, data)
                        wp.synchronize()
                        if not all(
                            np.isfinite(a.numpy()).all() for a in (data.qpos, data.qvel, data.qacc)
                        ):
                            raise ValueError(f"Nonfinite state at step {i + 1}")
                        metrics["completed_steps"] = i + 1
                    elapsed = float(data.time.numpy()[0])
                    if not math.isclose(
                        elapsed, steps * model.opt.timestep, rel_tol=1e-3, abs_tol=1e-8
                    ):
                        raise ValueError(f"Unexpected simulation time {elapsed:g}")
                    metrics["simulated_s"] = elapsed
    except Exception as exc:
        return result(False, f"Warp {phase} failed: {type(exc).__name__}: {exc}")
    return result(True)
