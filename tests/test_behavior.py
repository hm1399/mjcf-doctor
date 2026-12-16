"""Regression cases for silent physical changes, export, and false passes."""

from __future__ import annotations

import json
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np
import pytest

from mjcf_doctor import ExitCode, FixConfig, TargetEngine, fix_model, inspect_model, run_smoke
from mjcf_doctor.artifacts import inertia_tensor
from mjcf_doctor.cli import main
from mjcf_doctor.loader import load_model
from mjcf_doctor.smoke.cases import run_s4_joint_sweep

pytestmark = pytest.mark.smoke
CPU = TargetEngine.MUJOCO
FLOOR = '<geom name="ground" type="plane" size="2 2 .1"/>'


def _model(path: Path, body: str, extra: str = "") -> Path:
    path.write_text(
        f'<mujoco><compiler angle="radian"/>{extra}<worldbody>{body}</worldbody></mujoco>'
    )
    return path


def test_reversed_urdf_requires_explicit_decision(tmp_path: Path, fixtures_dir: Path) -> None:
    p = fixtures_dir / "broken_arm.urdf"
    blocked = fix_model(p, tmp_path / "blocked")
    assert blocked.exit_code == ExitCode.UNRESOLVED_ERRORS
    assert not blocked.outputs.fixed_xml and not list((tmp_path / "blocked").glob("*fixed.xml"))
    assert {f.opt_in for f in blocked.findings if f.action == "error"} == {
        "--apply limits",
        "--apply inertia",
    }
    rep = fix_model(
        p, tmp_path / "ok", FixConfig(target=CPU, apply={"limits", "inertia", "contacts"})
    )
    assert rep.exit_code == 0 and rep.verification["reloaded"]
    m = mj.MjModel.from_xml_path(rep.outputs.fixed_xml)
    assert m.jnt_limited[m.joint("joint1").id]
    np.testing.assert_allclose(m.joint("joint1").range, [-1.5, 1.5])
    assert not m.jnt_limited[m.joint("joint2").id]
    assert not m.dof_armature.any() and not m.dof_damping.any()


def test_no_mass_change_on_decomp(tmp_path: Path, l_shaped_stl: Path) -> None:
    asset = f'<asset><mesh name="L" file="{l_shaped_stl.name}"/></asset>'
    p = _model(
        tmp_path / "shape.xml",
        '<body name="piece"><joint/><geom type="mesh" mesh="L" mass=".025"/></body>',
        asset,
    )
    rep = fix_model(p, tmp_path / "out", FixConfig(target=CPU, convex_decomp=True))
    assert rep.exit_code == 0 and rep.summary.fixes_applied == 1
    a = mj.MjModel.from_xml_path(str(p))
    b = mj.MjModel.from_xml_path(rep.outputs.fixed_xml)
    assert b.ngeom > 1 and b.body_mass[1] == pytest.approx(0.025)
    np.testing.assert_allclose(a.body_ipos, b.body_ipos, atol=1e-6)
    np.testing.assert_allclose(inertia_tensor(a, 1), inertia_tensor(b, 1), atol=1e-9)
    assert str(tmp_path) not in Path(rep.outputs.fixed_xml).read_text()
    assert Path(rep.outputs.diff_patch).read_text()
    new = fix_model(
        rep.outputs.fixed_xml, tmp_path / "second", FixConfig(target=CPU, convex_decomp=True)
    )
    assert new.summary.fixes_applied == 0 and new.exit_code == 0
    (tmp_path / "out").rename(tmp_path / "moved")
    assert mj.MjModel.from_xml_path(new.outputs.fixed_xml).ngeom == b.ngeom


@pytest.mark.parametrize("approve", [False, True])
def test_keep_ground_and_mechanical_stop(tmp_path: Path, approve: bool) -> None:
    cfg = FixConfig(target=CPU, apply={"contacts"} if approve else set())
    ball = '<body name="ball" pos="0 0 .4"><freejoint/><geom size=".05"/></body>'
    p = _model(tmp_path / "drop.xml", FLOOR + ball)
    rep = fix_model(p, tmp_path / "out", cfg)
    assert rep.exit_code == 0
    m = mj.MjModel.from_xml_path(rep.outputs.fixed_xml)
    d = mj.MjData(m)
    mj.mj_step(m, d, nstep=500)
    assert d.qpos[2] == pytest.approx(0.05, abs=0.001)
    stop = '<geom type="box" size=".05 .1 .1" pos=".3 0 0"/><body name="carriage"><joint type="slide" axis="1 0 0" range="-.1 .201"/><geom size=".05" mass="1"/></body>'
    rep = fix_model(_model(tmp_path / "stop.xml", stop), tmp_path / "stop", cfg)
    m = mj.MjModel.from_xml_path(rep.outputs.fixed_xml)
    assert m.nexclude == 0
    d = mj.MjData(m)
    d.qpos[0] = 0.201
    mj.mj_forward(m, d)
    assert d.ncon == 1


def test_no_bad_candidate_on_rounding(tmp_path: Path) -> None:
    p = _model(
        tmp_path / "tight.xml",
        '<body><joint type="slide" limited="true" range=".1 .10000001" ref=".1"/><geom size=".05"/></body>',
    )
    r = fix_model(p, tmp_path / "out", FixConfig(target=CPU))
    assert r.smoke_before.passed == 4
    if r.exit_code:
        assert not r.outputs.fixed_xml
        assert any(f.sub_id == "C1" for f in r.findings)
        assert not list((tmp_path / "out").glob("*.xml"))
    else:
        m = mj.MjModel.from_xml_path(r.outputs.fixed_xml)
        assert m.jnt_limited[0] and m.jnt_range[0, 0] < m.jnt_range[0, 1]


def test_relocation_changes_real_diff(tmp_path: Path, convex_box_stl: Path) -> None:
    p = _model(
        tmp_path / "box.xml",
        '<geom type="mesh" mesh="g"/>',
        f'<asset><mesh name="g" file="{convex_box_stl.name}"/></asset>',
    )
    r = fix_model(p, tmp_path / "out", FixConfig(target=CPU, run_smoke=False))
    assert r.summary.fixes_applied == 0 and r.verification["reloaded"]
    assert "meshes/" in Path(r.outputs.diff_patch).read_text()
    assert Path(r.outputs.meshes_dir).is_dir()


def test_s2_one_second_and_s3_home_floor(tmp_path: Path) -> None:
    p = _model(
        tmp_path / "test.xml",
        '<body><joint/><geom size=".1"/></body>',
        '<option timestep=".0001"/>',
    )
    s = run_smoke(p, FixConfig(target=CPU, smoke_cases=("S2",))).smoke_before.cases[0]
    assert s.passed and s.metrics["simulated_s"] == pytest.approx(1.0)
    home = '<keyframe><key name="home" qpos="0 0 .3 1 0 0 0"/></keyframe>'
    p = _model(
        tmp_path / "home.xml", '<body pos="0 0 1"><freejoint/><geom size=".1"/></body>', home
    )
    case = run_smoke(p, FixConfig(target=CPU, smoke_cases=("S3",))).smoke_before.cases[0]
    assert case.passed and case.metrics["synthetic_floor_z"] == pytest.approx(0.198)
    assert case.metrics["initial_penetration_m"] == 0
    assert case.metrics["end_window_peak_body_linvel_mps"] < 1e-4


def test_unrelated_contact_cannot_mask_acceleration(tmp_path: Path) -> None:
    spring = '<body name="rotor" pos="0 0 1"><joint name="theta" stiffness="10" range="-1 1"/><inertial pos="0 0 0" mass="1" diaginertia=".001 .001 .001"/><geom size=".05"/></body>'
    touch = '<body name="slider" pos="1 0 .099"><joint name="slide" type="slide" axis="1 0 0" range="-.1 .1"/><geom size=".1" mass="1"/></body>'
    for floor in ("", FLOOR):
        s = run_s4_joint_sweep(
            load_model(_model(tmp_path / "spring.xml", floor + touch + spring)).spec
        )
        assert not s.passed
        assert s.metrics["max_abs_qacc"] == pytest.approx(10000)
        assert s.metrics["peak_swept_joint"] == "theta"
        peak = s.metrics["peak_acceleration"]
        assert peak["joint"] == "theta" and peak["unit"] == "rad/s^2"
        assert s.metrics["max_angular_acceleration_radps2"] == pytest.approx(10000)
        assert s.metrics["max_linear_acceleration_mps2"] == pytest.approx(0)
        assert bool(peak["contact_pairs"]) == bool(floor)
        if floor:
            assert peak["contact_pairs"][0]["kind"] == "environment"
            assert "slider" in peak["contact_pairs"][0]["bodies"]
        assert not s.metrics["self_contact_joints"]
        if floor:
            assert s.metrics["max_contact_qacc"] == pytest.approx(10000)


def test_preserve_small_mass(tmp_path: Path) -> None:
    p = _model(
        tmp_path / "tiny.xml",
        '<body name="light"><joint/><inertial pos="0 0 0" mass=".00005" diaginertia="3e-9 3e-9 3e-9"/><geom type="box" size=".01 .01 .01"/></body>',
    )
    rep = fix_model(p, tmp_path / "result", FixConfig(target=CPU))
    m = mj.MjModel.from_xml_path(rep.outputs.fixed_xml)
    assert rep.summary.fixes_applied == 0
    assert m.body_mass[1] == pytest.approx(0.00005)
    np.testing.assert_allclose(m.body_inertia[1], [3e-9] * 3)


def test_ball_lower_bound_and_read_only(tmp_path: Path) -> None:
    p = _model(
        tmp_path / "ball.xml", '<body><joint type="ball" range=".1 .4"/><geom size=".1"/></body>'
    )
    orig = p.read_bytes()
    rep = inspect_model(p, FixConfig(target=CPU, run_smoke=False))
    assert rep.exit_code == 1 and any(f.sub_id == "R5.4" for f in rep.findings)
    assert p.read_bytes() == orig


def test_warp_absent_is_not_a_pass(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setitem(sys.modules, "mujoco_warp", None)
    p = _model(tmp_path / "test.xml", '<body><joint/><geom size=".1"/></body>')
    baseline = run_smoke(p)
    assert baseline.exit_code == 0 and baseline.summary.status == "review"
    assert baseline.verification["warp"] == "not_verified"
    assert baseline.smoke_before.executed == 4
    assert run_smoke(p, FixConfig(require_warp=True)).exit_code == ExitCode.SMOKE_FAILED
    assert main(["smoke", str(p), "--cases", "S5"]) == 3
    assert main(["inspect", str(p), "--require-warp", "--no-smoke"]) == 2


def test_mcp_real_tool_roundtrip(tmp_path: Path) -> None:
    p = _model(tmp_path / "test.xml", '<body><joint/><geom size=".1"/></body>')
    requests = [
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": "2024-11-05"},
        },
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "mjcf_smoke", "arguments": {"input_path": str(p), "cases": ["S5"]}},
        },
    ]
    proc = subprocess.run(
        [sys.executable, "-m", "mjcf_doctor.mcp_server", "--allowed-root", str(tmp_path)],
        text=True,
        capture_output=True,
        input="".join(json.dumps(r) + "\n" for r in requests),
        timeout=90,
        check=True,
    )
    messages = [json.loads(line) for line in proc.stdout.splitlines()]
    assert [m["id"] for m in messages] == [1, 2]
    payload = messages[1]["result"]["structuredContent"]
    assert payload["verification"]["warp"] in {"not_verified", "loaded_cpu"}
    assert messages[1]["result"]["isError"] == (payload["exit_code"] != 0)


def test_inspect_diagnostics_and_minimal_warp(
    tmp_path: Path, fixtures_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    p = fixtures_dir / "broken_mjwarp.xml"
    report = tmp_path / "r.json"
    assert (
        main(["inspect", str(p), "--warp-profile", "4.x", "--no-smoke", "--json", str(report)]) == 1
    )
    data = json.loads(report.read_text())
    assert data["summary"]["errors"] == 3
    text = capsys.readouterr().out
    assert "PGS" in text and "option.solver" in text and "No changes applied" in text
    assert "switched to" not in text and "clamped to" not in text
    result = fix_model(
        p, tmp_path / "fixed", FixConfig(warp_profile="4.x", apply={"warp"}, run_smoke=False)
    )
    assert result.summary.fixes_applied == 3
    assert result.exit_code == 0
    xml = ET.parse(result.outputs.fixed_xml)
    assert not xml.findall(".//exclude")
    assert xml.find(".//option").get("integrator") == "implicit"
    assert float(xml.find(".//geom[@name='g_box_a']").get("margin")) == pytest.approx(0.01)


def test_legacy_margin_requires_separate_consent(fixtures_dir: Path, tmp_path: Path) -> None:
    source = fixtures_dir / "broken_mjwarp.xml"
    report = fix_model(
        source,
        tmp_path / "legacy",
        FixConfig(apply={"warp"}, warp_profile="3.8.1", run_smoke=False),
    )
    assert report.exit_code == 1 and not report.outputs.fixed_xml
    issues = [f for f in report.findings if f.sub_id == "R6.6"]
    assert issues and all(f.action == "error" and f.opt_in == "--apply margins" for f in issues)


def test_static_scene_does_not_pass_empty_sweep(tmp_path: Path) -> None:
    p = _model(tmp_path / "scene.xml", FLOOR)
    full = run_smoke(p, FixConfig(target=CPU))
    assert full.summary.status == "review"
    assert full.smoke_before.passed == 3
    case = full.smoke_before.get_case("S4_JOINT_SWEEP")
    assert case.skipped and not case.passed
    assert main(["smoke", str(p), "--target", "mujoco", "--cases", "S4"]) == 3


def test_valid_zero_dynamics_are_informational(tmp_path: Path) -> None:
    p = _model(
        tmp_path / "rotor.xml", '<body><joint damping="0" armature="0"/><geom size=".1"/></body>'
    )
    report = inspect_model(p, FixConfig(target=CPU, strict=True))
    assert report.exit_code == 0 and report.summary.status == "pass"
    assert any(f.severity == "info" and f.opt_in == "--apply dynamics" for f in report.findings)


@pytest.mark.parametrize("mass, inertia", [(".00005", "-.01 .01 .01"), ("0", "3e-9 3e-9 3e-9")])
def test_mass_and_inertia_repairs_do_not_replace_valid_components(
    tmp_path: Path, mass: str, inertia: str
) -> None:
    p = _model(
        tmp_path / "tiny.xml",
        f'<body><joint/><inertial pos="0 0 0" mass="{mass}" diaginertia="{inertia}"/><geom size=".01"/></body>',
    )
    r = fix_model(p, tmp_path / "out", FixConfig(target=CPU, apply={"inertia"}, run_smoke=False))
    assert r.verification["reloaded"], r.findings
    m = mj.MjModel.from_xml_path(r.outputs.fixed_xml)
    if mass != "0":
        assert m.body_mass[1] == pytest.approx(float(mass))
    else:
        np.testing.assert_allclose(m.body_inertia[1], [3e-9] * 3)


def test_applied_parameters_visible_without_verbose(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    p = _model(tmp_path / "wheel.xml", '<body><joint name="spin"/><geom size=".02"/></body>')
    assert (
        main(
            [
                "fix",
                str(p),
                "--target",
                "mujoco",
                "--apply",
                "dynamics",
                "-o",
                str(tmp_path / "out"),
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "FIXED" in out and "joint.spin" in out and "armature" in out and "damping" in out
    assert main(["smoke", str(p), "--target", "mujoco", "--cases", "S5"]) == 2


def test_unrelated_previous_export_is_preserved_and_flagged(
    tmp_path: Path, fixtures_dir: Path
) -> None:
    out = tmp_path / "old"
    out.mkdir()
    earlier = out / "broken_arm_fixed.xml"
    earlier.write_text("<mujoco/>")
    r = fix_model(fixtures_dir / "broken_arm.urdf", out, FixConfig(target=CPU))
    assert r.exit_code == 1 and r.outputs.fixed_xml is None
    assert any(f.sub_id == "E1" for f in r.findings)
    assert earlier.read_text() == "<mujoco/>"
