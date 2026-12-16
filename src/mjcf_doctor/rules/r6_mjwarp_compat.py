"""R6_MJWARP_COMPAT: Static compatibility checks with explicit optional repairs."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

import mujoco

from mjcf_doctor.loader import safe_compile
from mjcf_doctor.rules.base import RuleContext
from mjcf_doctor.types import Change, Finding, FixAction, Severity, TargetEngine

_MJ_MINMU = 1e-5
_MJWARP_MIN_TOLERANCE = 1e-6
_DENSE_JACOBIAN_NV_LIMIT = 60
_GEOM_PLUGIN_MAX_ATTRS = 128


def _collect_enum_flags(enum_cls: object, names: list[tuple[str, str]]) -> list[tuple[str, int]]:
    out: list[tuple[str, int]] = []
    for label, attr in names:
        val = getattr(enum_cls, attr, None)
        if val is not None:
            out.append((label, int(val)))
    return out


def _collect_enum_map(enum_cls: object, attrs: list[str]) -> dict[int, str]:
    out: dict[int, str] = {}
    for attr in attrs:
        val = getattr(enum_cls, attr, None)
        if val is not None:
            out[int(val)] = attr
    return out


_UNSUPPORTED_DISABLE_FLAGS: list[tuple[str, int]] = _collect_enum_flags(
    mujoco.mjtDisableBit,
    [("MIDPHASE", "mjDSBL_MIDPHASE"), ("AUTORESET", "mjDSBL_AUTORESET")],
)

_UNSUPPORTED_ENABLE_FLAGS: list[tuple[str, int]] = _collect_enum_flags(
    mujoco.mjtEnableBit,
    [
        ("OVERRIDE", "mjENBL_OVERRIDE"),
        ("FWDINV", "mjENBL_FWDINV"),
        ("SLEEP", "mjENBL_SLEEP"),
        ("DIAGEXACT", "mjENBL_DIAGEXACT"),
        ("IPC", "mjENBL_IPC"),
    ],
)

_UNSUPPORTED_EQ_TYPES: dict[int, str] = _collect_enum_map(
    mujoco.mjtEq,
    ["mjEQ_DISTANCE", "mjEQ_FLEXVERT", "mjEQ_FLEXSTRAIN"],
)

_UNSUPPORTED_COLLISION_GEOM_TYPES: dict[int, str] = _collect_enum_map(
    mujoco.mjtGeom,
    ["mjGEOM_SKIN", "mjGEOM_TRIANGLE", "mjGEOM_SDF"],
)

_UNSUPPORTED_SENSOR_DATATYPES: dict[int, str] = _collect_enum_map(
    mujoco.mjtDataType,
    ["mjDATATYPE_AXIS", "mjDATATYPE_QUATERNION"],
)

_UNSUPPORTED_INTEGRATORS: set[int] = set(
    _collect_enum_map(mujoco.mjtIntegrator, ["mjINT_IMPLICIT", "mjINT_DISCRETE"]).keys()
)
_MJINT_DISCRETE: int | None = (
    int(mujoco.mjtIntegrator.mjINT_DISCRETE)
    if hasattr(mujoco.mjtIntegrator, "mjINT_DISCRETE")
    else None
)


def _active_geom_friction_indices(condim: int) -> list[int]:
    indices: list[int] = []
    if condim >= 3:
        indices.append(0)
    if condim >= 4:
        indices.append(1)
    if condim >= 6:
        indices.append(2)
    return indices


def _active_pair_friction_indices(condim: int) -> list[int]:
    indices: list[int] = []
    if condim >= 3:
        indices.extend([0, 1])
    if condim >= 4:
        indices.append(2)
    if condim >= 6:
        indices.extend([3, 4])
    return indices


def _plugin_attr_count(spec: mujoco.MjSpec, plugin_ref: object) -> int:
    """Count configured attributes for a plugin reference if discoverable."""
    inst_name = getattr(plugin_ref, "name", "")
    for plg in spec.plugins:
        if inst_name and plg.name == inst_name:
            cfg = getattr(plg, "config", None)
            if isinstance(cfg, dict):
                return len(cfg)
    return 0


def warp_profile(requested: str) -> str:
    """Prefer a declared target, then the installed version, then shared checks."""
    if requested != "auto":
        return requested
    try:
        installed = version("mujoco-warp")
    except PackageNotFoundError:
        return "common"
    if installed.startswith("4."):
        return "4.x"
    return "3.8.1" if installed == "3.8.1" else "common"


def _legacy_margin_risks(model: mujoco.MjModel, multi: bool, native: bool) -> set[str]:
    """Enumerate possible dynamic pairs using compiled masks and excludes."""
    box = int(mujoco.mjtGeom.mjGEOM_BOX)
    mesh = int(mujoco.mjtGeom.mjGEOM_MESH)
    candidates = [
        i
        for i, t in enumerate(model.geom_type)
        if t in (box, mesh) and (model.geom_contype[i] or model.geom_conaffinity[i])
    ]
    excluded = {int(n) for n in model.exclude_signature}
    pairs = {
        tuple(sorted((int(i), int(j))))
        for i, j in zip(model.pair_geom1, model.pair_geom2, strict=True)
    }
    risks = set()
    parent_filter = not (model.opt.disableflags & int(mujoco.mjtDisableBit.mjDSBL_FILTERPARENT))
    for index, i in enumerate(candidates):
        for j in candidates[index + 1 :]:
            if (i, j) in pairs or not (model.geom_margin[i] or model.geom_margin[j]):
                continue
            if not multi and not (native and model.geom_type[i] == model.geom_type[j] == box):
                continue
            if not (
                (model.geom_contype[i] & model.geom_conaffinity[j])
                or (model.geom_contype[j] & model.geom_conaffinity[i])
            ):
                continue
            b1, b2 = sorted((int(model.geom_bodyid[i]), int(model.geom_bodyid[j])))
            w1, w2 = int(model.body_weldid[b1]), int(model.body_weldid[b2])
            if w1 == w2 or (b1 << 16 | b2) in excluded:
                continue
            if (
                parent_filter
                and w1
                and w2
                and (
                    model.body_weldid[model.body_parentid[w1]] == w2
                    or model.body_weldid[model.body_parentid[w2]] == w1
                )
            ):
                continue
            risks.update((model.geom(i).name or f"geom_{i}", model.geom(j).name or f"geom_{j}"))
    return risks


class R6MjwarpCompatRule:
    """Static, version-sensitive checks. The runtime probe remains independent."""

    rule_id: str = "R6_MJWARP_COMPAT"
    name: str = "MuJoCo Warp compatibility checks"
    targets: frozenset[TargetEngine] = frozenset({TargetEngine.MJWARP})

    def run(self, ctx: RuleContext) -> list[Finding]:
        findings: list[Finding] = []
        spec = ctx.spec
        opt = spec.option
        apply = ctx.allows(Change.WARP)
        profile = warp_profile(ctx.config.warp_profile)
        legacy = profile == "3.8.1"

        # R6.1: Solver PGS -> NEWTON
        if opt.solver == mujoco.mjtSolver.mjSOL_PGS:
            if apply:
                opt.solver = mujoco.mjtSolver.mjSOL_NEWTON
            findings.append(
                Finding(
                    rule_id=self.rule_id,
                    sub_id="R6.1",
                    severity=Severity.ERROR,
                    action=FixAction.FIXED if apply else FixAction.WARN,
                    element="option.solver",
                    message="PGS solver is unsupported in mujoco_warp; switched to NEWTON.",
                    before="PGS",
                    after="NEWTON",
                )
            )

        has_fluid = (float(opt.density) > 0.0) or (float(opt.viscosity) > 0.0)

        # R6.2: Integrator IMPLICIT / DISCRETE -> IMPLICITFAST or EULER
        if legacy and int(opt.integrator) in _UNSUPPORTED_INTEGRATORS:
            before_int = mujoco.mjtIntegrator(opt.integrator).name
            if (
                _MJINT_DISCRETE is not None and int(opt.integrator) == _MJINT_DISCRETE
            ) or has_fluid:
                target_int = mujoco.mjtIntegrator.mjINT_EULER
            else:
                target_int = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
            if apply:
                opt.integrator = target_int
            findings.append(
                Finding(
                    rule_id=self.rule_id,
                    sub_id="R6.2",
                    severity=Severity.ERROR,
                    action=FixAction.FIXED if apply else FixAction.WARN,
                    element="option.integrator",
                    message=(
                        f"Integrator {before_int} is unsupported in mujoco_warp; "
                        f"switched to {target_int.name}."
                    ),
                    before=before_int,
                    after=target_int.name,
                )
            )

        # R6.3: IMPLICITFAST + fluid -> EULER
        if legacy and opt.integrator == mujoco.mjtIntegrator.mjINT_IMPLICITFAST and has_fluid:
            if apply:
                opt.integrator = mujoco.mjtIntegrator.mjINT_EULER
            findings.append(
                Finding(
                    rule_id=self.rule_id,
                    sub_id="R6.3",
                    severity=Severity.ERROR,
                    action=FixAction.FIXED if apply else FixAction.WARN,
                    element="option.integrator",
                    message=(
                        "IMPLICITFAST with non-zero fluid density/viscosity is unsupported in "
                        "mujoco_warp; switched to EULER."
                    ),
                    before="mjINT_IMPLICITFAST",
                    after="mjINT_EULER",
                )
            )

        # R6.4: noslip_iterations > 0 -> 0
        if int(opt.noslip_iterations) > 0 and (legacy or int(opt.integrator) == _MJINT_DISCRETE):
            prev_noslip = int(opt.noslip_iterations)
            if apply:
                opt.noslip_iterations = 0
            findings.append(
                Finding(
                    rule_id=self.rule_id,
                    sub_id="R6.4",
                    severity=Severity.ERROR,
                    action=FixAction.FIXED if apply else FixAction.WARN,
                    element="option.noslip_iterations",
                    message=(
                        f"noslip_iterations={prev_noslip} is unsupported in mujoco_warp; "
                        "reset to 0."
                    ),
                    before=prev_noslip,
                    after=0,
                )
            )

        # R6.7: Unsupported disableflags / enableflags
        cleared_disable: list[str] = []
        new_disable = int(opt.disableflags)
        for flag_name, bit in _UNSUPPORTED_DISABLE_FLAGS:
            if new_disable & bit:
                cleared_disable.append(flag_name)
                new_disable &= ~bit
        if cleared_disable:
            if apply:
                opt.disableflags = new_disable
            findings.append(
                Finding(
                    rule_id=self.rule_id,
                    sub_id="R6.7",
                    severity=Severity.WARNING,
                    action=FixAction.FIXED if apply else FixAction.WARN,
                    element="option.disableflags",
                    message=(f"Unsupported mujoco_warp disableflags {cleared_disable} cleared."),
                    before=cleared_disable,
                    after=[],
                )
            )

        cleared_enable: list[str] = []
        new_enable = int(opt.enableflags)
        for flag_name, bit in _UNSUPPORTED_ENABLE_FLAGS:
            if flag_name == "SLEEP" and not legacy:
                continue
            if new_enable & bit:
                cleared_enable.append(flag_name)
                new_enable &= ~bit
        if cleared_enable:
            if apply:
                opt.enableflags = new_enable
            findings.append(
                Finding(
                    rule_id=self.rule_id,
                    sub_id="R6.7",
                    severity=Severity.WARNING,
                    action=FixAction.FIXED if apply else FixAction.WARN,
                    element="option.enableflags",
                    message=(f"Unsupported mujoco_warp enableflags {cleared_enable} cleared."),
                    before=cleared_enable,
                    after=[],
                )
            )

        # R6.8: Blocking plugins (never silently deleted)
        for body in spec.bodies:
            if body.plugin.active:
                findings.append(
                    Finding(
                        rule_id=self.rule_id,
                        sub_id="R6.8",
                        severity=Severity.ERROR,
                        action=FixAction.ERROR,
                        element=f"body.{body.name or '<unnamed>'}.plugin",
                        message=(
                            f"Body '{body.name}' uses plugin '{body.plugin.plugin_name}', "
                            "which is unsupported in mujoco_warp."
                        ),
                        before=body.plugin.plugin_name or body.plugin.name,
                        after=None,
                    )
                )
        for act in spec.actuators:
            if act.plugin.active:
                findings.append(
                    Finding(
                        rule_id=self.rule_id,
                        sub_id="R6.8",
                        severity=Severity.ERROR,
                        action=FixAction.ERROR,
                        element=f"actuator.{act.name or '<unnamed>'}.plugin",
                        message=(
                            f"Actuator '{act.name}' uses plugin '{act.plugin.plugin_name}', "
                            "which is unsupported in mujoco_warp."
                        ),
                        before=act.plugin.plugin_name or act.plugin.name,
                        after=None,
                    )
                )
        for sens in spec.sensors:
            if sens.type == mujoco.mjtSensor.mjSENS_PLUGIN or sens.plugin.active:
                findings.append(
                    Finding(
                        rule_id=self.rule_id,
                        sub_id="R6.8",
                        severity=Severity.ERROR,
                        action=FixAction.ERROR,
                        element=f"sensor.{sens.name or '<unnamed>'}.plugin",
                        message=(
                            f"Sensor '{sens.name}' uses plugin '{sens.plugin.plugin_name}', "
                            "which is unsupported in mujoco_warp."
                        ),
                        before=sens.plugin.plugin_name or sens.plugin.name,
                        after=None,
                    )
                )
        for geom in spec.geoms:
            if geom.plugin.active:
                n_attrs = _plugin_attr_count(spec, geom.plugin)
                if n_attrs > _GEOM_PLUGIN_MAX_ATTRS:
                    findings.append(
                        Finding(
                            rule_id=self.rule_id,
                            sub_id="R6.8",
                            severity=Severity.ERROR,
                            action=FixAction.ERROR,
                            element=f"geom.{geom.name or '<unnamed>'}.plugin",
                            message=(
                                f"Geom '{geom.name}' plugin has {n_attrs} > "
                                f"{_GEOM_PLUGIN_MAX_ATTRS} attributes, unsupported in mujoco_warp."
                            ),
                            before=n_attrs,
                            after=None,
                        )
                    )

        # R6.9: Unsupported equalities & sensors / contact sensor bound to SITE
        for idx, eq in enumerate(spec.equalities):
            eq_type = int(eq.type)
            if not legacy and _UNSUPPORTED_EQ_TYPES.get(eq_type) == "mjEQ_FLEXSTRAIN":
                continue
            if eq_type in _UNSUPPORTED_EQ_TYPES:
                eq_label = eq.name or f"equality_{idx}"
                findings.append(
                    Finding(
                        rule_id=self.rule_id,
                        sub_id="R6.9",
                        severity=Severity.ERROR,
                        action=FixAction.ERROR,
                        element=f"equality.{eq_label}",
                        message=(
                            f"Equality '{eq_label}' type {_UNSUPPORTED_EQ_TYPES[eq_type]} "
                            "is unsupported in mujoco_warp."
                        ),
                        before=_UNSUPPORTED_EQ_TYPES[eq_type],
                        after=None,
                    )
                )

        for idx, sens in enumerate(spec.sensors):
            slabel = sens.name or f"sensor_{idx}"
            dt = int(sens.datatype)
            if legacy and dt in _UNSUPPORTED_SENSOR_DATATYPES:
                findings.append(
                    Finding(
                        rule_id=self.rule_id,
                        sub_id="R6.9",
                        severity=Severity.WARNING,
                        action=FixAction.WARN,
                        element=f"sensor.{slabel}",
                        message=(
                            f"Sensor '{slabel}' uses datatype {_UNSUPPORTED_SENSOR_DATATYPES[dt]}, "
                            "unsupported in mujoco_warp 3.8.1."
                        ),
                        before=_UNSUPPORTED_SENSOR_DATATYPES[dt],
                        after=None,
                    )
                )
            if (
                legacy
                and sens.type == mujoco.mjtSensor.mjSENS_CONTACT
                and (
                    sens.objtype == mujoco.mjtObj.mjOBJ_SITE
                    or sens.reftype == mujoco.mjtObj.mjOBJ_SITE
                )
            ):
                findings.append(
                    Finding(
                        rule_id=self.rule_id,
                        sub_id="R6.9",
                        severity=Severity.WARNING,
                        action=FixAction.WARN,
                        element=f"sensor.{slabel}",
                        message=(
                            f"Contact sensor '{slabel}' is bound to a SITE (in mujoco_warp "
                            "3.8.1 SITE indices are misread as GEOM IDs); bind to GEOM or BODY."
                        ),
                        before="mjOBJ_SITE",
                        after=None,
                    )
                )

        if profile == "4.x":
            for i, camera in enumerate(spec.cameras):
                if any(getattr(camera, "distortion", ())):
                    findings.append(
                        Finding(
                            self.rule_id,
                            "R6.12",
                            Severity.ERROR,
                            FixAction.ERROR,
                            f"camera.{camera.name or i}",
                            "Warp 4.1 rejects camera lens distortion. Check the required calibration.",
                        )
                    )
        # Friction is a physical parameter, not a loading prerequisite.
        apply = ctx.allows(Change.FRICTION)
        # R6.10: Float32 friction & tolerance floors
        for idx, geom in enumerate(spec.geoms):
            if geom.contype == 0 and geom.conaffinity == 0:
                continue
            glabel = geom.name or f"geom_{idx}"
            active_idx = _active_geom_friction_indices(int(geom.condim))
            fric = [float(x) for x in geom.friction]
            new_fric = list(fric)
            changed = False
            for fi in active_idx:
                if new_fric[fi] < _MJ_MINMU:
                    new_fric[fi] = _MJ_MINMU
                    changed = True
            if changed:
                if apply:
                    geom.friction = new_fric
                findings.append(
                    Finding(
                        rule_id=self.rule_id,
                        sub_id="R6.10",
                        severity=Severity.WARNING,
                        action=FixAction.FIXED if apply else FixAction.WARN,
                        element=f"geom.{glabel}.friction",
                        message=(
                            f"Geom '{glabel}' active friction < {_MJ_MINMU} (NaN risk on "
                            f"float32 GPU); clamped to >= {_MJ_MINMU}."
                        ),
                        before=fric,
                        after=new_fric,
                    )
                )

        for idx, pair in enumerate(spec.pairs):
            plabel = pair.name or f"pair_{idx}"
            active_idx = _active_pair_friction_indices(int(pair.condim))
            fric = [float(x) for x in pair.friction]
            new_fric = list(fric)
            changed = False
            for fi in active_idx:
                if fi < len(new_fric) and new_fric[fi] < _MJ_MINMU:
                    new_fric[fi] = _MJ_MINMU
                    changed = True
            if changed:
                if apply:
                    pair.friction = new_fric
                findings.append(
                    Finding(
                        rule_id=self.rule_id,
                        sub_id="R6.10",
                        severity=Severity.WARNING,
                        action=FixAction.FIXED if apply else FixAction.WARN,
                        element=f"pair.{plabel}.friction",
                        message=(
                            f"Pair '{plabel}' active friction < {_MJ_MINMU}; clamped to >= {_MJ_MINMU}."
                        ),
                        before=fric,
                        after=new_fric,
                    )
                )

        if float(opt.tolerance) < _MJWARP_MIN_TOLERANCE:
            findings.append(
                Finding(
                    self.rule_id,
                    "R6.10",
                    Severity.INFO,
                    FixAction.INFO,
                    "option.tolerance",
                    "Warp raises the tolerance internally for float32. Source preserved.",
                    float(opt.tolerance),
                    _MJWARP_MIN_TOLERANCE,
                )
            )
        apply = ctx.allows(Change.WARP)

        # Compile-assisted checks: R6.5 (nv > 60 + DENSE) and R6.6 (MULTICCD/NATIVECCD + margin)
        compiled_model: mujoco.MjModel | None = None
        try:
            compiled_model = safe_compile(spec)
        except Exception:
            compiled_model = None

        # R6.5: nv > 60 and jacobian == DENSE -> SPARSE
        nv = int(compiled_model.nv) if compiled_model is not None else self._estimate_nv(spec)
        if nv > _DENSE_JACOBIAN_NV_LIMIT and opt.jacobian == mujoco.mjtJacobian.mjJAC_DENSE:
            if apply:
                opt.jacobian = mujoco.mjtJacobian.mjJAC_SPARSE
            findings.append(
                Finding(
                    rule_id=self.rule_id,
                    sub_id="R6.5",
                    severity=Severity.ERROR,
                    action=FixAction.FIXED if apply else FixAction.WARN,
                    element="option.jacobian",
                    message=(
                        f"nv={nv} > {_DENSE_JACOBIAN_NV_LIMIT} with DENSE jacobian raises "
                        "ValueError in mujoco_warp; switched to SPARSE."
                    ),
                    before="mjJAC_DENSE",
                    after="mjJAC_SPARSE",
                )
            )

        # R6.6 changes contact distances and needs approval separate from the solver.
        apply = ctx.allows(Change.MARGINS)
        use_multiccd = (int(opt.disableflags) & int(mujoco.mjtDisableBit.mjDSBL_MULTICCD)) == 0
        use_nativeccd = (int(opt.disableflags) & int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)) == 0

        if legacy and compiled_model is not None and (use_multiccd or use_nativeccd):
            box_mesh_types = {mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_MESH}
            risks = _legacy_margin_risks(compiled_model, use_multiccd, use_nativeccd)
            for idx, geom in enumerate(spec.geoms):
                if float(geom.margin) == 0.0:
                    continue
                if geom.contype == 0 and geom.conaffinity == 0:
                    continue
                if (geom.name or f"geom_{idx}") not in risks:
                    continue
                prev_margin = float(geom.margin)
                glabel = geom.name or f"geom_{idx}"
                if apply:
                    geom.margin = 0.0
                findings.append(
                    Finding(
                        rule_id=self.rule_id,
                        sub_id="R6.6",
                        severity=Severity.ERROR,
                        action=FixAction.FIXED if apply else FixAction.WARN,
                        element=f"geom.{glabel}.margin",
                        message=(
                            f"Geom '{glabel}' ({mujoco.mjtGeom(geom.type).name}) has non-zero margin "
                            f"{prev_margin} with MULTICCD/NATIVECCD enabled; reset to 0.0."
                        ),
                        before=prev_margin,
                        after=0.0,
                    )
                )

            geom_by_name = {g.name: g for g in spec.geoms if g.name}
            for idx, pair in enumerate(spec.pairs):
                if float(pair.margin) == 0.0:
                    continue
                g1 = geom_by_name.get(pair.geomname1)
                g2 = geom_by_name.get(pair.geomname2)
                if g1 is None or g2 is None:
                    continue
                t1, t2 = g1.type, g2.type
                is_risky = (use_multiccd and t1 in box_mesh_types and t2 in box_mesh_types) or (
                    use_nativeccd
                    and t1 == mujoco.mjtGeom.mjGEOM_BOX
                    and t2 == mujoco.mjtGeom.mjGEOM_BOX
                )
                if not is_risky:
                    continue
                prev_margin = float(pair.margin)
                plabel = pair.name or f"pair_{idx}"
                if apply:
                    pair.margin = 0.0
                findings.append(
                    Finding(
                        rule_id=self.rule_id,
                        sub_id="R6.6",
                        severity=Severity.ERROR,
                        action=FixAction.FIXED if apply else FixAction.WARN,
                        element=f"pair.{plabel}.margin",
                        message=(
                            f"Pair '{plabel}' has non-zero margin {prev_margin} with "
                            "MULTICCD/NATIVECCD enabled; reset to 0.0."
                        ),
                        before=prev_margin,
                        after=0.0,
                    )
                )

        # R6.11: Unsupported active collision GeomTypes in mujoco_warp
        for idx, geom in enumerate(spec.geoms):
            if geom.contype == 0 and geom.conaffinity == 0:
                continue
            gtype = int(geom.type)
            if geom.type == mujoco.mjtGeom.mjGEOM_SDF and geom.plugin.active:
                continue
            if gtype in _UNSUPPORTED_COLLISION_GEOM_TYPES:
                glabel = geom.name or f"geom_{idx}"
                tname = _UNSUPPORTED_COLLISION_GEOM_TYPES[gtype]
                findings.append(
                    Finding(
                        rule_id=self.rule_id,
                        sub_id="R6.11",
                        severity=Severity.ERROR,
                        action=FixAction.ERROR,
                        element=f"geom.{glabel}",
                        message=(
                            f"Active collision geom '{glabel}' uses {tname}, which is "
                            "unsupported in mujoco_warp."
                        ),
                        before=tname,
                        after=None,
                    )
                )

        # Keep proposed and applied changes distinct in every adapter.
        for f in findings:
            if f.after is None or f.severity is Severity.INFO:
                continue
            category = {"R6.10": Change.FRICTION, "R6.6": Change.MARGINS}.get(f.sub_id, Change.WARP)
            f.opt_in = f"--apply {category.value}"
            if f.sub_id == "R6.7":
                f.severity = Severity.ERROR
            if f.action is FixAction.WARN:
                if f.severity is Severity.ERROR:
                    f.action = FixAction.ERROR
                if f.sub_id == "R6.7":
                    f.message = f"Unsupported Warp flags {f.before}. Review before clearing."
                else:
                    f.message = f.message.split(";")[0] + f". Suggested value: {f.after}."
        return findings

    @staticmethod
    def _estimate_nv(spec: mujoco.MjSpec) -> int:
        dof_map = {
            mujoco.mjtJoint.mjJNT_FREE: 6,
            mujoco.mjtJoint.mjJNT_BALL: 3,
            mujoco.mjtJoint.mjJNT_SLIDE: 1,
            mujoco.mjtJoint.mjJNT_HINGE: 1,
        }
        return sum(dof_map.get(j.type, 1) for j in spec.joints)
