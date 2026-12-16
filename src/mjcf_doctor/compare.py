"""Compare compiled robot properties and a synchronized passive simulation."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import mujoco as mj
import numpy as np

from mjcf_doctor.artifacts import inertia_tensor
from mjcf_doctor.loader import load_model, safe_compile
from mjcf_doctor.pipeline import SCHEMA_VERSION, TOOL_VERSION
from mjcf_doctor.report.json_report import json_safe
from mjcf_doctor.types import ExitCode, InputModelError


@dataclass(slots=True)
class ComparisonReport:
    inputs: dict[str, Any]
    summary: dict[str, Any]
    changes: list[dict[str, Any]]
    contacts: dict[str, Any]
    motion: dict[str, Any]
    exit_code: ExitCode

    def to_dict(self) -> dict[str, Any]:
        return json_safe(
            {
                "schema_version": SCHEMA_VERSION,
                "tool_version": TOOL_VERSION,
                "command": "compare",
                "mujoco_version": mj.__version__,
                **asdict(self),
                "exit_code": int(self.exit_code),
            }
        )

    def render(self, *, markdown: bool = False, limit: int | None = None) -> str:
        s = self.summary
        lines = [
            f"Model comparison | {s['status'].upper()} | {len(self.changes)} property changes",
            f"{Path(self.inputs['before']['path']).name} -> {Path(self.inputs['after']['path']).name}",
            f"Total body mass    {s['mass_kg_before']:.8g} -> {s['mass_kg_after']:.8g} kg",
            f"Observed contact pairs    {len(self.contacts['removed'])} removed, {len(self.contacts['added'])} added",
        ]
        for key in ("removed", "added"):
            for pair in self.contacts[key][:limit]:
                lines.append(f"  {key}    {pair[0]} / {pair[1]}")
        for c in self.changes[:limit]:
            lines.append(f"{c['element']}  {c['property']}    {c['before']} -> {c['after']}")
        if limit and len(self.changes) > limit:
            lines.append(
                f"  {len(self.changes) - limit} more changes. Use --json or --md for all details."
            )
        motion = self.motion
        if motion["status"] == "completed":
            lines.extend(
                [
                    f"Matched simulation    {motion['duration_s']:.5g} s, {motion['steps']} steps",
                    f"Peak body position difference    {motion['peak_body_delta_m']:.6g} m"
                    + (f" ({motion['peak_body']})" if motion["peak_body"] else ""),
                    f"Peak joint rotation difference    {motion['peak_angle_delta_rad']:.6g} rad",
                    f"Peak joint translation difference    {motion['peak_translation_delta_m']:.6g} m",
                ]
            )
            if motion["compared_sites"]:
                lines.append(
                    f"Peak site position difference    {motion['peak_site_delta_m']:.6g} m"
                    + (f" ({motion['peak_site']})" if motion["peak_site"] else "")
                )
            for name, values in motion["driven"].items():
                lines.append(
                    f"{name} displacement    {values['before']:.8g} -> {values['after']:.8g} {values['unit']}"
                    + (
                        f" ({values['change_pct']:+.3g}% magnitude)"
                        if values["change_pct"] is not None
                        else ""
                    )
                )
        else:
            lines.append(f"Motion {motion['status']}    {motion['reason']}")
        if self.inputs["before"]["dropped_visuals"] or self.inputs["after"]["dropped_visuals"]:
            lines.append("Some URDF visuals were omitted. See JSON for file names.")
        result = "\n".join(lines) + "\n"
        if not markdown:
            return result
        return "# mjcf-doctor comparison\n\n" + "".join(
            "    " + line + "\n" for line in result.splitlines()
        )


def _names(m: mj.MjModel, kind: str) -> dict[str, int]:
    count = {
        "body": m.nbody,
        "joint": m.njnt,
        "geom": m.ngeom,
        "site": m.nsite,
        "actuator": m.nactuator,
        "pair": m.npair,
    }[kind]
    get = getattr(m, kind)
    names = {}
    for i in range(count):
        key = get(i).name or f"<{kind}#{i}>"
        if key in names:
            raise InputModelError(f"Ambiguous {kind} label {key}")
        names[key] = i
    return names


def _pair_names(m: mj.MjModel, body_names: list[str]) -> list[list[str]]:
    return sorted(
        [
            sorted([body_names[int(x) >> 16], body_names[int(x) & 65535]])
            for x in m.exclude_signature
        ]
    )


def _record(changes: list[dict[str, Any]], element: str, key: str, a: Any, b: Any) -> None:
    if isinstance(a, np.ndarray):
        a = a.tolist()
    if isinstance(b, np.ndarray):
        b = b.tolist()
    if a == b:
        return
    if (
        isinstance(a, (float, list))
        and isinstance(b, (float, list))
        and key != "exclusions"
        and np.shape(a) == np.shape(b)
        and np.allclose(a, b, rtol=1e-5, atol=1e-9)
    ):
        return
    changes.append({"element": element, "property": key, "before": a, "after": b})


def _canonical_quat(q: np.ndarray) -> np.ndarray:
    # q and -q represent the same rotation.
    return -q if q[np.argmax(abs(q))] < 0 else q


def _body_label(m: mj.MjModel, i: int) -> str:
    return m.body(int(i)).name or f"<body#{i}>"


def _body_fields(m: mj.MjModel, bid: int) -> dict[str, Any]:
    return {
        "mass_kg": float(m.body_mass[bid]),
        "com_local_m": m.body_ipos[bid],
        "inertia_kg_m2": inertia_tensor(m, bid),
        "position_m": m.body_pos[bid],
        "parent": _body_label(m, m.body_parentid[bid]),
        "orientation": _canonical_quat(m.body_quat[bid]),
    }


def _joint_fields(m: mj.MjModel, i: int) -> dict[str, Any]:
    adr = int(m.jnt_dofadr[i])
    end = int(m.jnt_dofadr[i + 1]) if i + 1 < m.njnt else m.nv
    start = int(m.jnt_qposadr[i])
    stop = int(m.jnt_qposadr[i + 1]) if i + 1 < m.njnt else m.nq

    def position(values: np.ndarray) -> np.ndarray:
        q = values[start:stop].copy()
        if len(q) >= 4:
            q[-4:] = _canonical_quat(q[-4:])
        return q

    return {
        "qpos0": position(m.qpos0),
        "qpos_spring": position(m.qpos_spring),
        "type": mj.mjtJoint(int(m.jnt_type[i])).name,
        "body": _body_label(m, m.jnt_bodyid[i]),
        "position_m": m.jnt_pos[i],
        "stiffness": np.asarray(m.jnt_stiffness[i]).tolist(),
        "frictionloss": m.dof_frictionloss[adr:end],
        "limited": bool(m.jnt_limited[i]),
        "range": m.jnt_range[i],
        "axis": m.jnt_axis[i],
        "armature": m.dof_armature[adr:end],
        "damping": m.dof_damping[adr:end],
    }


def _geom_fields(m: mj.MjModel, i: int) -> dict[str, Any]:
    mesh_hash = None
    if m.geom_type[i] == mj.mjtGeom.mjGEOM_MESH:
        index = m.geom_dataid[i]
        start = m.mesh_vertadr[index]
        first = m.mesh_faceadr[index]
        mesh_hash = hashlib.sha256(
            m.mesh_vert[start : start + m.mesh_vertnum[index]].tobytes()
            + m.mesh_face[first : first + m.mesh_facenum[index]].tobytes()
        ).hexdigest()
    return {
        "mesh_sha256": mesh_hash,
        "body": _body_label(m, m.geom_bodyid[i]),
        "position_m": m.geom_pos[i],
        "orientation": _canonical_quat(m.geom_quat[i]),
        "type": mj.mjtGeom(int(m.geom_type[i])).name,
        "contype": int(m.geom_contype[i]),
        "conaffinity": int(m.geom_conaffinity[i]),
        "margin_m": float(m.geom_margin[i]),
        "gap_m": float(m.geom_gap[i]),
        "condim": int(m.geom_condim[i]),
        "priority": int(m.geom_priority[i]),
        "solref": m.geom_solref[i],
        "solimp": m.geom_solimp[i],
        "friction": m.geom_friction[i],
        "size": m.geom_size[i],
    }


def _site_fields(m: mj.MjModel, i: int) -> dict[str, Any]:
    return {
        "body": _body_label(m, m.site_bodyid[i]),
        "position_m": m.site_pos[i],
        "orientation": _canonical_quat(m.site_quat[i]),
    }


def _label(m: mj.MjModel, kind: str, i: int) -> str | None:
    if i < 0:
        return None
    return getattr(m, kind)(int(i)).name or f"<{kind}#{i}>"


def _pair_fields(m: mj.MjModel, i: int) -> dict[str, Any]:
    left, right = sorted(_label(m, "geom", g) for g in (m.pair_geom1[i], m.pair_geom2[i]))
    return {
        "geom1": left,
        "geom2": right,
        "condim": int(m.pair_dim[i]),
        "margin_m": float(m.pair_margin[i]),
        "gap_m": float(m.pair_gap[i]),
        "friction": m.pair_friction[i],
        "solref": m.pair_solref[i],
        "solimp": m.pair_solimp[i],
        "solreffriction": m.pair_solreffriction[i],
    }


def _actuator_fields(m: mj.MjModel, i: int) -> dict[str, Any]:
    trn = mj.mjtTrn(int(m.actuator_trntype[i])).name
    kind = {
        "mjTRN_JOINT": "joint",
        "mjTRN_JOINTINPARENT": "joint",
        "mjTRN_TENDON": "tendon",
        "mjTRN_SITE": "site",
        "mjTRN_BODY": "body",
        "mjTRN_SLIDERCRANK": "site",
    }.get(trn)
    first, second = m.actuator_trnid[i]
    fields = {"transmission": trn, "target": _label(m, kind, first) if kind else int(first)}
    if kind == "site":
        fields["other_site"] = _label(m, "site", second)
    for field in (
        "gear",
        "gainprm",
        "biasprm",
        "dynprm",
        "gaintype",
        "biastype",
        "dyntype",
        "ctrllimited",
        "ctrlrange",
        "forcelimited",
        "forcerange",
        "actlimited",
        "actrange",
        "armature",
        "damping",
    ):
        data = getattr(m, "actuator_" + field, None)
        if data is not None:
            fields[field] = np.asarray(data[i]).tolist()
    return fields


def _properties(a: mj.MjModel, b: mj.MjModel) -> list[dict[str, Any]]:
    changes = []
    for kind, fields in (
        ("joint", _joint_fields),
        ("body", _body_fields),
        ("geom", _geom_fields),
        ("pair", _pair_fields),
        ("site", _site_fields),
        ("actuator", _actuator_fields),
    ):
        left, right = _names(a, kind), _names(b, kind)
        for name in sorted(left.keys() | right.keys()):
            path = f"{kind}.{name}"
            if name not in left or name not in right:
                _record(changes, path, "present", name in left, name in right)
                continue
            x, y = fields(a, left[name]), fields(b, right[name])
            for prop in x:
                _record(changes, path, prop, x[prop], y[prop])
    _record(
        changes,
        "contact",
        "exclusions",
        _pair_names(a, list(_names(a, "body"))),
        _pair_names(b, list(_names(b, "body"))),
    )
    for k in (
        "timestep",
        "gravity",
        "solver",
        "jacobian",
        "iterations",
        "cone",
        "impratio",
        "density",
        "viscosity",
        "wind",
        "integrator",
        "disableflags",
        "enableflags",
        "noslip_iterations",
        "tolerance",
    ):
        _record(changes, "option", k, getattr(a.opt, k), getattr(b.opt, k))
    return changes


def _touches(m: mj.MjModel, d: mj.MjData, names: list[str]) -> set[tuple[str, str]]:
    result = set()
    for i in range(d.ncon):
        g, h = int(d.contact[i].geom1), int(d.contact[i].geom2)
        if min(g, h) >= 0:
            result.add(tuple(sorted((names[g], names[h]))))
    return result


def _rot_angle(p: np.ndarray, q: np.ndarray) -> float:
    return 2 * math.acos(min(1.0, abs(float(np.dot(p, q)))))


def _motion(
    a: mj.MjModel, b: mj.MjModel, seconds: float, effort: dict[str, float], zero_gravity: bool
) -> tuple[dict[str, Any], dict[str, Any]]:
    joints = [_names(m, "joint") for m in (a, b)]
    bodies = [_names(m, "body") for m in (a, b)]
    labels = [list(_names(m, "geom")) for m in (a, b)]
    sites = [_names(m, "site") for m in (a, b)]
    seen = [set(), set()]
    contacts = {"before": [], "after": [], "added": [], "removed": []}

    def observe() -> None:
        contacts.update(
            before=sorted(seen[0]),
            after=sorted(seen[1]),
            added=sorted(seen[1] - seen[0]),
            removed=sorted(seen[0] - seen[1]),
        )

    for key, value in effort.items():
        if not math.isfinite(value) or any(
            key not in lookup
            or int(m.jnt_type[lookup[key]])
            not in (int(mj.mjtJoint.mjJNT_HINGE), int(mj.mjtJoint.mjJNT_SLIDE))
            for m, lookup in zip((a, b), joints, strict=True)
        ):
            raise InputModelError(
                f"Effort requires a finite value and a shared hinge or slide joint: {key!r}"
            )
    if joints[0].keys() != joints[1].keys() or any(
        a.jnt_type[i] != b.jnt_type[joints[1][key]] for key, i in joints[0].items()
    ):
        return {
            "status": "skipped",
            "reason": "Joint sets or types differ. Cannot align states.",
        }, contacts
    dt = min(float(a.opt.timestep), float(b.opt.timestep), 0.002)
    if not dt > 0 or not math.isfinite(seconds) or seconds <= 0 or seconds / dt > 50000:
        raise InputModelError("Positive simulation duration with at most 50000 steps required.")
    steps = math.ceil(seconds / dt)
    dt = seconds / steps
    gravity_flag = int(mj.mjtDisableBit.mjDSBL_GRAVITY)
    gravity = (
        np.zeros(3)
        if zero_gravity or int(a.opt.disableflags) & gravity_flag
        else a.opt.gravity.copy()
    )
    x, y = mj.MjData(a), mj.MjData(b)
    addresses = {}
    offsets = []
    for name, i in joints[0].items():
        j = joints[1][name]
        kind = int(a.jnt_type[i])
        w = {int(mj.mjtJoint.mjJNT_FREE): 7, int(mj.mjtJoint.mjJNT_BALL): 4}.get(kind, 1)
        left_adr, right_adr = int(a.jnt_qposadr[i]), int(b.jnt_qposadr[j])
        y.qpos[right_adr : right_adr + w] = x.qpos[left_adr : left_adr + w]
        offsets.append((left_adr, right_adr, w, kind))
        if name in effort:
            addresses[name] = (
                left_adr,
                right_adr,
                "m" if kind == mj.mjtJoint.mjJNT_SLIDE else "rad",
            )
            x.qfrc_applied[a.jnt_dofadr[i]] = effort[name]
            y.qfrc_applied[b.jnt_dofadr[j]] = effort[name]
    common = sorted(bodies[0].keys() & bodies[1].keys())
    body_ids = [[ids[n] for n in common] for ids in bodies]
    common_sites = sorted(sites[0].keys() & sites[1].keys())
    site_ids = [[ids[n] for n in common_sites] for ids in sites]
    peak_site_dist = 0.0
    worst_site = None
    peak_dist = peak_angle = peak_slide = 0.0
    worst = None
    settings = {
        "dt": dt,
        "steps": steps,
        "duration_s": seconds,
        "gravity": gravity.tolist(),
        "effort": effort,
        "start": "before.qpos0",
        "actuation": False,
    }
    for m in (a, b):
        m.opt.timestep = dt
        m.opt.gravity[:] = gravity
        # Apply the baseline's effective gravity even if one source disables gravity.
        m.opt.disableflags = (int(m.opt.disableflags) & ~gravity_flag) | int(
            mj.mjtDisableBit.mjDSBL_ACTUATION
        )
    for step in range(steps + 1):
        for k, (m, d) in enumerate(((a, x), (b, y))):
            if step:
                mj.mj_step(m, d)
            mj.mj_forward(m, d)
            if any(d.warning.number) or not all(
                np.isfinite(t).all() for t in (d.qpos, d.qvel, d.qacc, d.xpos)
            ):
                observe()
                return {
                    **settings,
                    "status": "failed",
                    "reason": f"{'before' if k == 0 else 'after'} model unstable at step {step}",
                }, contacts
            seen[k].update(_touches(m, d, labels[k]))
        diff = np.linalg.norm(x.xpos[body_ids[0]] - y.xpos[body_ids[1]], axis=1)
        if len(diff) and float(diff.max()) > peak_dist:
            peak_dist = float(diff.max())
            worst = common[int(np.argmax(diff))]
        if common_sites:
            gaps = np.linalg.norm(x.site_xpos[site_ids[0]] - y.site_xpos[site_ids[1]], axis=1)
            if float(gaps.max()) > peak_site_dist:
                peak_site_dist = float(gaps.max())
                worst_site = common_sites[int(np.argmax(gaps))]
        for left_adr, right_adr, width, kind in offsets:
            if width == 1:
                val = abs(float(x.qpos[left_adr] - y.qpos[right_adr]))
                if kind == mj.mjtJoint.mjJNT_HINGE:
                    peak_angle = max(peak_angle, val)
                else:
                    peak_slide = max(peak_slide, val)
            else:
                if width == 7:
                    peak_slide = max(
                        peak_slide,
                        float(
                            np.linalg.norm(
                                x.qpos[left_adr : left_adr + 3] - y.qpos[right_adr : right_adr + 3]
                            )
                        ),
                    )
                peak_angle = max(
                    peak_angle,
                    _rot_angle(
                        x.qpos[left_adr + width - 4 : left_adr + width],
                        y.qpos[right_adr + width - 4 : right_adr + width],
                    ),
                )
    observe()
    driven = {
        name: {
            "before": float(x.qpos[left_adr] - a.qpos0[left_adr]),
            "after": float(y.qpos[right_adr] - a.qpos0[left_adr]),
            "unit": unit,
        }
        for name, (left_adr, right_adr, unit) in addresses.items()
    }
    for values in driven.values():
        old, new = values["before"], values["after"]
        values["change_pct"] = (abs(new) / abs(old) - 1) * 100 if abs(old) > 1e-12 else None
    return {
        **settings,
        "status": "completed",
        "peak_body_delta_m": peak_dist,
        "peak_body": worst,
        "compared_sites": len(common_sites),
        "peak_site_delta_m": peak_site_dist if common_sites else None,
        "peak_site": worst_site,
        "peak_translation_delta_m": peak_slide,
        "peak_angle_delta_rad": peak_angle,
        "driven": driven,
    }, contacts


def compare_models(
    before: Path | str,
    after: Path | str,
    *,
    package_paths: dict[str, Path] | None = None,
    seconds: float = 0.1,
    effort: dict[str, float] | None = None,
    zero_gravity: bool = False,
    strict: bool = False,
    json_path: Path | str | None = None,
    md_path: Path | str | None = None,
) -> ComparisonReport:
    """Compare properties and short responses, returning structured evidence for review."""
    if not math.isfinite(seconds) or seconds <= 0:
        raise InputModelError("seconds must be finite and positive")
    paths = [Path(p).resolve() for p in (json_path, md_path) if p]
    if len(set(paths)) != len(paths) or any(Path(p).resolve() in paths for p in (before, after)):
        raise InputModelError(
            "Comparison reports must have distinct paths separate from both inputs."
        )
    models = []
    inputs = {}
    for key, p in (("before", before), ("after", after)):
        loaded = load_model(p, package_paths)
        inputs[key] = {
            "path": str(loaded.input_path),
            "sha256": loaded.sha256,
            "dropped_visuals": loaded.dropped_unsupported_visual_meshes,
        }
        try:
            models.append(safe_compile(loaded.spec))
        except Exception as exc:
            raise InputModelError(f"{key} model failed compilation: {exc}") from exc
    a, b = models
    changes = _properties(a, b)
    motion, contacts = _motion(a, b, seconds, effort or {}, zero_gravity)
    changed = bool(
        changes
        or (motion.get("peak_site_delta_m") or 0) > 1e-6
        or contacts["added"]
        or contacts["removed"]
        or motion["status"] != "completed"
        or any(
            motion.get(k, 0.0) > 1e-6
            for k in ("peak_body_delta_m", "peak_angle_delta_rad", "peak_translation_delta_m")
        )
        or any(item["dropped_visuals"] for item in inputs.values())
    )
    code = (
        ExitCode.SMOKE_FAILED
        if motion["status"] == "failed"
        else (ExitCode.UNRESOLVED_ERRORS if strict and changed else ExitCode.OK)
    )
    summary = {
        "status": "fail" if code else ("review" if changed else "pass"),
        "changed": changed,
        "mass_kg_before": float(a.body_mass.sum()),
        "mass_kg_after": float(b.body_mass.sum()),
        "property_changes": len(changes),
    }
    report = ComparisonReport(inputs, summary, changes, contacts, motion, code)
    for p, body in (
        (
            json_path,
            json.dumps(report.to_dict(), indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        ),
        (md_path, report.render(markdown=True)),
    ):
        if p:
            Path(p).parent.mkdir(exist_ok=True, parents=True)
            Path(p).write_text(body, encoding="utf-8")
    return report
