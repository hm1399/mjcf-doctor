"""Unit tests covering every deterministic rule R1-R6 and sub-rule."""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
import pytest

from mjcf_doctor.loader import load_model, safe_compile
from mjcf_doctor.rules import RuleContext, run_rules
from mjcf_doctor.rules.r1_convex_decomp import R1ConvexDecompRule
from mjcf_doctor.rules.r2_inertia import R2InertiaPdRule, project_inertia_tensor
from mjcf_doctor.rules.r3_collision import R3AdjacentCollisionRule
from mjcf_doctor.rules.r4_joint_dynamics import R4JointDynamicsRule
from mjcf_doctor.rules.r5_joint_mapping import R5JointMappingRule
from mjcf_doctor.rules.r6_mjwarp_compat import R6MjwarpCompatRule
from mjcf_doctor.types import Change, FixAction, FixConfig, TargetEngine


@pytest.mark.unit
def test_r1_decomposes_nonconvex_collision_mesh_and_preserves_visual(
    tmp_path: Path,
    l_shaped_stl: Path,
    convex_box_stl: Path,
) -> None:
    xml_path = tmp_path / "mesh_bot.xml"
    xml_path.write_text(
        f"""<mujoco model="mesh_bot">
  <asset>
    <mesh name="l_mesh" file="{l_shaped_stl}"/>
    <mesh name="box_mesh" file="{convex_box_stl}"/>
  </asset>
  <worldbody>
    <body name="part" pos="0 0 0.2">
      <geom name="l_vis" type="mesh" mesh="l_mesh" contype="0" conaffinity="0"/>
      <geom name="l_col" type="mesh" mesh="l_mesh" contype="1" conaffinity="1"/>
      <geom name="b_col" type="mesh" mesh="box_mesh" contype="1" conaffinity="1"/>
    </body>
  </worldbody>
</mujoco>
""",
        encoding="utf-8",
    )
    out_dir = tmp_path / "out"
    loaded = load_model(xml_path)
    ctx = RuleContext(
        loaded=loaded,
        spec=loaded.spec,
        config=FixConfig(apply=frozenset(Change), convex_decomp=True),
        out_dir=out_dir,
    )
    findings = R1ConvexDecompRule().run(ctx)

    # Only l_col should be decomposed; l_vis (visual) and b_col (already convex) untouched
    assert len(findings) == 1
    assert findings[0].action is FixAction.FIXED
    assert findings[0].element == "geom.l_col"
    assert len(ctx.generated_meshes) >= 2
    assert all(p.is_file() for p in ctx.generated_meshes)
    assert loaded.spec.geom("l_vis") is not None
    assert loaded.spec.geom("b_col") is not None
    assert loaded.spec.geom("l_col") is None

    model = safe_compile(loaded.spec)
    assert model.ngeom >= 4


@pytest.mark.unit
def test_r2_inertia_projection_and_zero_mass_repair(tmp_path: Path) -> None:
    # Direct math check: negative eigenvalue + triangle violation
    bad = np.array([[-0.01, 0.02, 0.0], [0.02, 0.001, 0.0], [0.0, 0.0, 0.5]])
    lam, q_mat, repaired = project_inertia_tensor(bad)
    assert repaired
    assert np.all(lam >= 1e-6)
    assert lam[0] + lam[1] >= lam[2]
    assert np.isclose(np.linalg.det(q_mat), 1.0, atol=1e-6)

    # Idempotency on valid tensor
    valid = np.diag([0.02, 0.03, 0.04])
    _, _, repaired2 = project_inertia_tensor(valid)
    assert not repaired2

    # Model-level repair on zero mass + negative fullinertia
    xml = tmp_path / "bad_inertia.xml"
    xml.write_text(
        """<mujoco>
  <worldbody>
    <body name="link" pos="0 0 0.5">
      <joint name="j1" type="hinge" axis="0 1 0"/>
      <inertial pos="0 0 0" mass="0" fullinertia="-0.01 0.001 0.5 0.02 0 0"/>
      <geom type="box" size="0.1 0.1 0.1"/>
    </body>
  </worldbody>
</mujoco>
""",
        encoding="utf-8",
    )
    loaded = load_model(xml)
    ctx = RuleContext(
        loaded=loaded,
        spec=loaded.spec,
        config=FixConfig(apply=frozenset(Change), convex_decomp=True),
    )
    findings = R2InertiaPdRule().run(ctx)
    assert len(findings) == 1
    assert findings[0].action is FixAction.FIXED

    model = safe_compile(loaded.spec)
    assert model.body_mass[1] >= 1e-4
    assert np.all(model.body_inertia[1] >= 1e-6)
    # Re-run must be idempotent
    assert R2InertiaPdRule().run(ctx) == []


@pytest.mark.unit
def test_r3_static_base_weldid0_and_qpos0_penetration(fixtures_dir: Path) -> None:
    loaded = load_model(fixtures_dir / "broken_arm.urdf")
    ctx = RuleContext(
        loaded=loaded,
        spec=loaded.spec,
        config=FixConfig(apply=frozenset(Change), convex_decomp=True),
    )
    # Run R5 + R2 first so broken_arm.urdf compiles
    R5JointMappingRule().run(ctx)
    R2InertiaPdRule().run(ctx)

    # Confirm t=0 penetration exists BEFORE R3
    m_before = safe_compile(loaded.spec)
    d_before = mujoco.MjData(m_before)
    mujoco.mj_forward(m_before, d_before)
    assert d_before.ncon > 0

    findings = R3AdjacentCollisionRule().run(ctx)
    assert any(f.sub_id == "R3.1" and f.action is FixAction.FIXED for f in findings)

    # Confirm t=0 penetration drops to 0 AFTER R3
    m_after = safe_compile(loaded.spec)
    d_after = mujoco.MjData(m_after)
    mujoco.mj_forward(m_after, d_after)
    assert d_after.ncon == 0

    # Idempotent
    assert R3AdjacentCollisionRule().run(ctx) == []


@pytest.mark.unit
def test_r4_joint_dynamics_skips_free_and_respects_defaults(tmp_path: Path) -> None:
    xml = tmp_path / "dyn.xml"
    xml.write_text(
        """<mujoco>
  <default>
    <default class="damped">
      <joint damping="0.4" armature="0.02"/>
    </default>
  </default>
  <worldbody>
    <body name="root" pos="0 0 1">
      <freejoint name="fj"/>
      <geom type="sphere" size="0.1"/>
      <body name="c1" pos="0 0 0.2">
        <joint name="j_missing" type="hinge" axis="0 1 0"/>
        <geom type="sphere" size="0.05"/>
      </body>
      <body name="c2" pos="0 0 -0.2">
        <joint name="j_inherited" type="hinge" axis="0 1 0" class="damped"/>
        <geom type="sphere" size="0.05"/>
      </body>
    </body>
  </worldbody>
</mujoco>
""",
        encoding="utf-8",
    )
    loaded = load_model(xml)
    ctx = RuleContext(
        loaded=loaded,
        spec=loaded.spec,
        config=FixConfig(apply=frozenset(Change), convex_decomp=True),
    )
    findings = R4JointDynamicsRule().run(ctx)

    # Only j_missing fixed; fj (FREE) and j_inherited (defaults) untouched
    assert len(findings) == 1
    assert findings[0].element == "joint.j_missing"
    assert loaded.spec.joint("j_missing").armature == pytest.approx(0.01)
    assert loaded.spec.joint("j_missing").damping[0] == pytest.approx(0.1)
    assert loaded.spec.joint("fj").armature == 0.0
    assert loaded.spec.joint("fj").damping[0] == 0.0
    assert loaded.spec.joint("j_inherited").armature == pytest.approx(0.02)
    # Idempotent
    assert R4JointDynamicsRule().run(ctx) == []


@pytest.mark.unit
def test_r5_joint_mapping_hoist_normalize_swap_and_errors(
    fixtures_dir: Path, tmp_path: Path
) -> None:
    # Hoist dummy-root FREE joint
    loaded = load_model(fixtures_dir / "floating_dummy_root.xml")
    ctx = RuleContext(
        loaded=loaded,
        spec=loaded.spec,
        config=FixConfig(apply=frozenset(Change), convex_decomp=True),
    )
    findings = R5JointMappingRule().run(ctx)
    assert any(f.sub_id == "R5.1" and f.action is FixAction.FIXED for f in findings)
    model = safe_compile(loaded.spec)
    assert model.nbody == 3  # world, torso, leg

    # Blocking errors: non-dummy nested FREE joint, zero axis, degenerate limits, bad ball limit
    bad = tmp_path / "bad_joints.xml"
    bad.write_text(
        """<mujoco>
  <compiler angle="radian"/>
  <worldbody>
    <body name="arm" pos="0 0 1">
      <joint name="j_zero_axis" type="hinge" axis="0 0 0"/>
      <joint name="j_degen" type="hinge" axis="0 1 0" limited="true" range="0.5 0.5"/>
      <joint name="j_ball_bad" type="ball" limited="true" range="-0.2 1.0"/>
      <geom type="sphere" size="0.1"/>
      <body name="nested" pos="0 0 0.2">
        <freejoint name="bad_free"/>
        <joint name="extra_on_free" type="hinge" axis="0 0 1"/>
        <geom type="sphere" size="0.05"/>
      </body>
    </body>
  </worldbody>
</mujoco>
""",
        encoding="utf-8",
    )
    loaded_bad = load_model(bad)
    ctx_bad = RuleContext(
        loaded=loaded_bad,
        spec=loaded_bad.spec,
        config=FixConfig(apply=frozenset(Change), convex_decomp=True),
    )
    errs = R5JointMappingRule().run(ctx_bad)
    sub_ids = {(f.sub_id, f.action) for f in errs}
    assert ("R5.1", FixAction.ERROR) in sub_ids
    assert ("R5.2", FixAction.ERROR) in sub_ids
    assert ("R5.3", FixAction.ERROR) in sub_ids
    assert ("R5.4", FixAction.ERROR) in sub_ids


@pytest.mark.unit
def test_r6_mjwarp_compat_all_subrules_and_target_gating(
    fixtures_dir: Path, tmp_path: Path
) -> None:
    # Target MUJOCO skips R6 completely
    loaded_mj = load_model(fixtures_dir / "broken_mjwarp.xml")
    ctx_mj = RuleContext(
        loaded=loaded_mj,
        spec=loaded_mj.spec,
        config=FixConfig(target=TargetEngine.MUJOCO),
    )
    findings_mj = run_rules(ctx_mj)
    assert all(f.rule_id != "R6_MJWARP_COMPAT" for f in findings_mj)

    # Target MJWARP catches and fixes R6.1, R6.2, R6.4, R6.6, R6.7, R6.9(warn), R6.10
    loaded = load_model(fixtures_dir / "broken_mjwarp.xml")
    ctx = RuleContext(
        loaded=loaded,
        spec=loaded.spec,
        config=FixConfig(
            target=TargetEngine.MJWARP,
            apply={Change.WARP, Change.FRICTION, Change.MARGINS},
            warp_profile="3.8.1",
        ),
    )
    findings = R6MjwarpCompatRule().run(ctx)
    sub_ids = {f.sub_id for f in findings}
    assert {"R6.1", "R6.2", "R6.4", "R6.6", "R6.7", "R6.9", "R6.10"}.issubset(sub_ids)

    opt = loaded.spec.option
    assert opt.solver == mujoco.mjtSolver.mjSOL_NEWTON
    assert opt.integrator == mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    assert opt.noslip_iterations == 0
    assert opt.tolerance == pytest.approx(1e-8)  # Warp handles its own solver tolerance
    assert loaded.spec.geom("g_box_a").margin == 0.0
    assert loaded.spec.geom("g_box_a").friction[0] >= 1e-5
    assert (opt.disableflags & int(mujoco.mjtDisableBit.mjDSBL_MIDPHASE)) == 0
    assert (opt.enableflags & int(mujoco.mjtEnableBit.mjENBL_OVERRIDE)) == 0

    # Re-run: only the warn-only R6.9 SITE contact sensor remains (0 new fixes)
    rerun = R6MjwarpCompatRule().run(ctx)
    assert all(f.action in (FixAction.WARN, FixAction.INFO) for f in rerun)

    # Test R6.3 (IMPLICITFAST + fluid), R6.5 (nv > 60 + DENSE), R6.9 (blocking eq)
    many_joints = "\n".join(
        f'<joint name="j{i}" type="hinge" axis="0 0 1" armature="0.01" damping="0.1"/>'
        for i in range(62)
    )
    big = tmp_path / "big_mjwarp.xml"
    big.write_text(
        f"""<mujoco>
  <option integrator="implicitfast" density="1.2" jacobian="dense" tolerance="1e-6"/>
  <worldbody>
    <body name="b1" pos="0 0 1">
      {many_joints}
      <geom name="g1" type="sphere" size="0.1"/>
    </body>
    <body name="b2" pos="1 0 1">
      <geom name="g2" type="sphere" size="0.1"/>
    </body>
  </worldbody>
</mujoco>
""",
        encoding="utf-8",
    )
    loaded_big = load_model(big)
    eq = loaded_big.spec.add_equality(name="bad_eq")
    eq.type = mujoco.mjtEq.mjEQ_DISTANCE
    ctx_big = RuleContext(
        loaded=loaded_big,
        spec=loaded_big.spec,
        config=FixConfig(apply={Change.WARP}, warp_profile="3.8.1"),
    )
    f_big = R6MjwarpCompatRule().run(ctx_big)
    big_map = {(f.sub_id, f.action) for f in f_big}
    assert ("R6.3", FixAction.FIXED) in big_map
    assert ("R6.5", FixAction.FIXED) in big_map
    assert ("R6.9", FixAction.ERROR) in big_map
    assert loaded_big.spec.option.integrator == mujoco.mjtIntegrator.mjINT_EULER
    assert loaded_big.spec.option.jacobian == mujoco.mjtJacobian.mjJAC_SPARSE


@pytest.mark.unit
def test_r1_pil_free_textured_obj_and_max_faces_guard(tmp_path: Path, l_shaped_stl: Path) -> None:
    # Create a textured OBJ + MTL referencing a dummy PNG (must load without PIL!)
    mtl = tmp_path / "mat.mtl"
    mtl.write_text("newmtl texmat\nmap_Kd nonexistent_texture.png\n", encoding="utf-8")
    obj = tmp_path / "textured_l.obj"
    import trimesh

    raw = trimesh.load(str(l_shaped_stl), skip_materials=True)
    obj_text = "mtllib mat.mtl\nusemtl texmat\n" + trimesh.exchange.obj.export_obj(raw)
    obj.write_text(obj_text, encoding="utf-8")

    xml_path = tmp_path / "tex_bot.xml"
    xml_path.write_text(
        f"""<mujoco model="tex_bot">
  <asset><mesh name="tex_l" file="{obj}"/></asset>
  <worldbody>
    <body name="part" pos="0 0 0.2">
      <geom name="tex_col" type="mesh" mesh="tex_l" contype="1" conaffinity="1"/>
    </body>
  </worldbody>
</mujoco>
""",
        encoding="utf-8",
    )

    # With coacd_max_faces=10, the 20-face textured L-mesh must load PIL-free and skip cleanly (R1.2)
    loaded = load_model(xml_path)
    ctx = RuleContext(
        loaded=loaded,
        spec=loaded.spec,
        config=FixConfig(convex_decomp=True, coacd_max_faces=10),
        out_dir=tmp_path / "out_skip",
    )
    findings = R1ConvexDecompRule().run(ctx)
    assert len(findings) == 1
    assert findings[0].sub_id == "R1.2"
    assert findings[0].action is FixAction.SKIPPED
    assert findings[0].before["face_count"] == 20
    assert ctx.generated_meshes == []


@pytest.mark.unit
def test_r6_default_inherited_margin_and_r6_11_geom_type(tmp_path: Path) -> None:
    xml = tmp_path / "def_margin.xml"
    xml.write_text(
        """<mujoco>
  <default>
    <geom margin="0.008"/>
  </default>
  <option tolerance="1e-6"/>
  <worldbody>
    <body name="b1" pos="0 0 0.2">
      <joint name="slide1" type="slide" axis="1 0 0"/>
      <geom name="box1" type="box" size="0.1 0.1 0.1"/>
    </body>
    <body name="b2" pos="0.5 0 0.2">
      <joint name="slide2" type="slide" axis="1 0 0"/>
      <geom name="box2" type="box" size="0.1 0.1 0.1"/>
    </body>
  </worldbody>
</mujoco>
""",
        encoding="utf-8",
    )
    loaded = load_model(xml)
    ctx = RuleContext(
        loaded=loaded,
        spec=loaded.spec,
        config=FixConfig(target=TargetEngine.MJWARP, apply={Change.MARGINS}, warp_profile="3.8.1"),
    )
    margin_findings = R6MjwarpCompatRule().run(ctx)
    # Inject the unsupported type only after checking real compiled pairs.
    bad_g = loaded.spec.worldbody.add_geom(name="bad_skin", type=mujoco.mjtGeom.mjGEOM_SKIN)
    bad_g.contype = 1
    bad_g.conaffinity = 1

    ctx = RuleContext(
        loaded=loaded,
        spec=loaded.spec,
        config=FixConfig(
            target=TargetEngine.MJWARP,
            apply={Change.WARP, Change.FRICTION, Change.MARGINS},
            warp_profile="3.8.1",
        ),
    )
    findings = R6MjwarpCompatRule().run(ctx)
    by_sub = {(f.sub_id, f.element, f.action) for f in findings + margin_findings}
    assert ("R6.6", "geom.box1.margin", FixAction.FIXED) in by_sub
    assert ("R6.6", "geom.box2.margin", FixAction.FIXED) in by_sub
    assert ("R6.11", "geom.bad_skin", FixAction.ERROR) in by_sub
    assert loaded.spec.geom("box1").margin == 0.0
    assert loaded.spec.geom("box2").margin == 0.0


@pytest.mark.unit
def test_r3_welded_subbody_adjacent_to_static_parent(tmp_path: Path) -> None:
    """Fixed sub-body welded onto a movable child (e.g. hip -> thigh_rotor) penetrates static trunk."""
    xml = tmp_path / "welded_rotor.xml"
    xml.write_text(
        """<mujoco>
  <worldbody>
    <body name="trunk" pos="0 0 0">
      <geom name="trunk_col" type="box" size="0.15 0.1 0.05"/>
      <body name="hip" pos="0.1 0 0">
        <joint name="hip_j" type="hinge" axis="1 0 0"/>
        <inertial pos="0 0 0" mass="0.5" diaginertia="0.002 0.002 0.002"/>
        <body name="thigh_rotor" pos="0 0 0">
          <inertial pos="0 0 0" mass="0.1" diaginertia="0.001 0.001 0.001"/>
          <geom name="rotor_col" type="cylinder" size="0.06 0.04"/>
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>
""",
        encoding="utf-8",
    )
    loaded = load_model(xml)
    ctx = RuleContext(
        loaded=loaded,
        spec=loaded.spec,
        config=FixConfig(apply=frozenset(Change), convex_decomp=True),
    )
    findings = R3AdjacentCollisionRule().run(ctx)
    assert any(
        f.sub_id == "R3.3" and f.action is FixAction.FIXED and "thigh_rotor" in f.element
        for f in findings
    )
    model = safe_compile(loaded.spec)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    assert data.ncon == 0


@pytest.mark.unit
def test_r1_copy_geom_collision_props_tolerates_missing_solmix() -> None:
    """MuJoCo 4.x removed MjsGeom.solmix; copying geom props must stay cross-version safe."""
    from types import SimpleNamespace

    from mjcf_doctor.rules.r1_convex_decomp import _copy_geom_collision_props

    src = SimpleNamespace(
        pos=[0.1, 0.2, 0.3],
        quat=[1.0, 0.0, 0.0, 0.0],
        contype=2,
        conaffinity=3,
        condim=4,
        friction=[0.8, 0.01, 0.001],
        solref=[0.02, 1.0],
        solimp=[0.9, 0.95, 0.001, 0.5, 2.0],
        margin=0.002,
        gap=0.001,
        group=1,
        priority=2,
        rgba=[0.5, 0.5, 0.5, 1.0],
        material="rubber",
    )
    dst = SimpleNamespace(
        type=None,
        pos=[],
        quat=[],
        contype=0,
        conaffinity=0,
        condim=3,
        friction=[],
        solref=[],
        solimp=[],
        margin=0.0,
        gap=0.0,
        group=0,
        priority=0,
        rgba=[],
        material="",
    )
    _copy_geom_collision_props(src, dst)  # type: ignore[arg-type]
    assert dst.type == mujoco.mjtGeom.mjGEOM_MESH
    assert dst.contype == 2
    assert dst.conaffinity == 3
    assert dst.material == "rubber"
    assert not hasattr(dst, "solmix")
