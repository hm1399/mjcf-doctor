"""Unit tests for loader.py: format detection, package:// resolution, guardrails, safe_compile."""

from __future__ import annotations

from pathlib import Path

import mujoco
import pytest

from mjcf_doctor.loader import load_model, safe_compile
from mjcf_doctor.pipeline import inspect_model
from mjcf_doctor.types import FixConfig, InputModelError, ModelFormat, Severity


@pytest.mark.unit
def test_load_urdf_injects_discardvisual_and_fusestatic_false(fixtures_dir: Path) -> None:
    loaded = load_model(fixtures_dir / "broken_arm.urdf")
    assert loaded.model_format is ModelFormat.URDF
    assert "joint2" in loaded.urdf_continuous_joints
    # Visual geoms preserved (discardvisual=false) and base_link retained (fusestatic=false)
    body_names = {b.name for b in loaded.spec.bodies}
    assert "base_link" in body_names
    visual_geoms = [g for g in loaded.spec.geoms if g.contype == 0 and g.conaffinity == 0]
    assert len(visual_geoms) >= 2


@pytest.mark.unit
def test_package_uri_resolution_explicit_and_missing(tmp_path: Path, convex_box_stl: Path) -> None:
    pkg_root = tmp_path / "my_bot_desc"
    mesh_dir = pkg_root / "meshes"
    mesh_dir.mkdir(parents=True)
    target_stl = mesh_dir / "link.stl"
    target_stl.write_bytes(convex_box_stl.read_bytes())

    urdf = tmp_path / "robot.urdf"
    urdf.write_text(
        """<?xml version="1.0"?>
<robot name="pkg_bot">
  <link name="base_link">
    <inertial><mass value="1.0"/><inertia ixx="0.01" iyy="0.01" izz="0.01" ixy="0" ixz="0" iyz="0"/></inertial>
    <collision><geometry><mesh filename="package://my_bot_desc/meshes/link.stl"/></geometry></collision>
  </link>
</robot>
""",
        encoding="utf-8",
    )

    # Works via explicit --package-path
    loaded = load_model(urdf, package_paths={"my_bot_desc": pkg_root})
    assert len(loaded.spec.meshes) == 1
    model = safe_compile(loaded.spec)
    assert model.nmesh == 1

    # Missing package fails fast with InputModelError (exit code 2)
    bad_urdf = tmp_path / "bad_pkg.urdf"
    bad_urdf.write_text(
        urdf.read_text(encoding="utf-8").replace("my_bot_desc", "nonexistent_pkg_xyz"),
        encoding="utf-8",
    )
    with pytest.raises(InputModelError, match="nonexistent_pkg_xyz"):
        load_model(bad_urdf)


@pytest.mark.unit
def test_urdf_unsupported_visual_dae_mesh_is_dropped_with_warning(tmp_path: Path) -> None:
    meshes_dir = tmp_path / "meshes"
    meshes_dir.mkdir()
    (meshes_dir / "trunk.dae").write_text("<COLLADA/>", encoding="utf-8")

    urdf = tmp_path / "ros_bot.urdf"
    urdf.write_text(
        """<?xml version="1.0"?>
<robot name="ros_bot">
  <link name="trunk">
    <inertial><mass value="2.0"/><inertia ixx="0.02" iyy="0.02" izz="0.02" ixy="0" ixz="0" iyz="0"/></inertial>
    <visual><geometry><mesh filename="meshes/trunk.dae"/></geometry></visual>
    <collision><geometry><box size="0.2 0.1 0.1"/></geometry></collision>
  </link>
</robot>
""",
        encoding="utf-8",
    )

    loaded = load_model(urdf)
    assert len(loaded.dropped_unsupported_visual_meshes) == 1
    assert loaded.dropped_unsupported_visual_meshes[0].endswith("trunk.dae")
    model = safe_compile(loaded.spec)
    assert model.ngeom == 1  # collision box preserved

    report = inspect_model(urdf, config=FixConfig(run_smoke=False))
    l1 = [f for f in report.findings if f.rule_id == "LOADER" and f.sub_id == "L1"]
    assert len(l1) == 1
    assert l1[0].severity is Severity.WARNING


@pytest.mark.unit
def test_safe_compile_does_not_corrupt_spec_on_error() -> None:
    spec = mujoco.MjSpec.from_string(
        """
<mujoco>
  <worldbody>
    <body name="b1">
      <joint name="j1" type="hinge" axis="0 0 1"/>
      <inertial pos="0 0 0" mass="0" diaginertia="0 0 0"/>
      <geom type="sphere" size="0.1"/>
    </body>
  </worldbody>
</mujoco>
"""
    )
    with pytest.raises(ValueError):
        safe_compile(spec)

    # Because safe_compile compiled spec.copy(), mutating spec and recompiling still succeeds!
    b1 = spec.body("b1")
    b1.mass = 1.0
    b1.inertia = [0.01, 0.01, 0.01]
    model = safe_compile(spec)
    assert model.nbody == 2


@pytest.mark.unit
def test_malformed_xml_and_missing_file_raise_input_error(tmp_path: Path) -> None:
    with pytest.raises(InputModelError):
        load_model(tmp_path / "does_not_exist.xml")

    bad_xml = tmp_path / "broken.xml"
    bad_xml.write_text("<mujoco><unclosed>", encoding="utf-8")
    with pytest.raises(InputModelError, match="Malformed XML"):
        load_model(bad_xml)
