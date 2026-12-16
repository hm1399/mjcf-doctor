"""Use physically independent references for the comparison CLI, API and MCP."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mjcf_doctor import InputModelError, compare_models
from mjcf_doctor.cli import main
from mjcf_doctor.mcp_server import MjcfDoctorMcpServer

pytestmark = pytest.mark.smoke


def _rotor(path: Path, armature: float = 0.0, damping: float = 0.0, upper: float = 1.0) -> Path:
    body = f'<body name="rotor"><joint name="spin" range="-1 {upper}" armature="{armature}" damping="{damping}"/><inertial pos="0 0 0" mass="1" diaginertia=".01 .01 .01"/><geom name="disc" size=".1"/></body>'
    path.write_text(f'<mujoco><compiler angle="radian"/><worldbody>{body}</worldbody></mujoco>')
    return path


def test_torque_inertia_and_limits(tmp_path: Path) -> None:
    a, b = _rotor(tmp_path / "a.xml"), _rotor(tmp_path / "b.xml", armature=0.01, upper=1.5)
    r = compare_models(a, b, strict=True, effort={"spin": 0.1}, zero_gravity=True)
    assert r.exit_code == 1 and r.summary["changed"]
    assert {c["property"] for c in r.changes} == {"range", "armature"}
    drive = r.motion["driven"]["spin"]
    # A free symmetric rotor with twice the effective inertia must travel half as far.
    assert drive["after"] == pytest.approx(0.5 * drive["before"])
    assert drive["change_pct"] == pytest.approx(-50)
    assert r.motion["peak_angle_delta_rad"] > 0.02
    assert not r.contacts["added"]


def test_reordered_joints_match_by_name(tmp_path: Path) -> None:
    a = tmp_path / "a.xml"
    b = tmp_path / "b.xml"
    for path, order in ((a, ("a", "b")), (b, ("b", "a"))):
        parts = [
            f'<body name="{name}"><joint name="{name}"/><geom name="{name}" contype="0" conaffinity="0" size=".1"/></body>'
            for name in order
        ]
        path.write_text("<mujoco><worldbody>" + "".join(parts) + "</worldbody></mujoco>")
    r = compare_models(a, b, effort={"a": 1.0}, strict=True)
    assert r.exit_code == 0 and r.motion["peak_angle_delta_rad"] == 0


def test_contacts_and_excludes(tmp_path: Path) -> None:
    a, b = tmp_path / "a.xml", tmp_path / "b.xml"
    body = '<worldbody><geom name="floor" type="plane" size="2 2 .1"/><body name="ball" pos="0 0 .055"><freejoint/><geom name="round" size=".05"/></body></worldbody>'
    a.write_text(f"<mujoco>{body}</mujoco>")
    b.write_text(f'<mujoco>{body}<contact><exclude body1="world" body2="ball"/></contact></mujoco>')
    r = compare_models(a, b)
    assert r.contacts["removed"] == [("floor", "round")]
    assert r.changes[0]["property"] == "exclusions"
    assert r.motion["peak_body_delta_m"] > 0.01


def test_compare_cli_and_invalid_effort(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    p = _rotor(tmp_path / "rotor.xml")
    q = _rotor(tmp_path / "b.xml", damping=0.1)
    dest = tmp_path / "compare.json"
    md = tmp_path / "compare.md"
    shared = [
        "compare",
        str(p),
        str(q),
        "--effort",
        "spin=0.1",
        "--json",
        str(dest),
        "--md",
        str(md),
    ]
    assert main(shared) == 0
    assert "spin displacement" in capsys.readouterr().out
    assert "rotor.xml" in md.read_text()
    assert json.loads(dest.read_text())["summary"]["changed"]
    assert main([*shared, "--strict"]) == 1
    assert main([*shared, "--effort", "spin=0"]) == 2
    assert main(["compare", str(p), str(q), "--effort", "foo=nan"]) == 2
    assert main(["compare", str(p), str(q), "--json", str(p)]) == 2
    assert main(["compare", str(q), str(q), "--strict"]) == 0
    with pytest.raises(InputModelError):
        compare_models(p, q, seconds=-1)


def test_structural_change_is_not_a_motion_pass(tmp_path: Path) -> None:
    a, b = _rotor(tmp_path / "a.xml"), tmp_path / "b.xml"
    b.write_text("<mujoco><worldbody/></mujoco>")
    r = compare_models(a, b, strict=True)
    assert r.motion["status"] == "skipped" and r.exit_code == 1
    assert r.summary["mass_kg_before"] == 1 and r.summary["mass_kg_after"] == 0


def test_compare_mcp_and_approved_edits(tmp_path: Path) -> None:
    a, b = _rotor(tmp_path / "a.xml"), _rotor(tmp_path / "b.xml", armature=0.01)
    server = MjcfDoctorMcpServer([tmp_path])

    def call(name: str, **args: object) -> dict:
        return server.handle_request(
            {
                "id": 1,
                "jsonrpc": "2.0",
                "method": "tools/call",
                "params": {"name": name, "arguments": {"input_path": str(a), **args}},
            }
        )

    r = call("mjcf_compare", after_path=str(b), effort={"spin": 0.1})
    assert r["result"]["structuredContent"]["summary"]["changed"]
    assert (
        call("mjcf_compare", after_path=str(tmp_path.parent / "other.xml"))["error"]["code"]
        == -32602
    )
    assert (
        call("mjcf_fix", out_dir=str(tmp_path / "out"), apply="dynamics")["error"]["code"] == -32602
    )
    assert (
        call("mjcf_fix", out_dir=str(tmp_path / "out"), convex_decomp="false")["error"]["code"]
        == -32602
    )
    assert (
        call("mjcf_fix", target="mujoco", out_dir=str(tmp_path / "out"))["result"][
            "structuredContent"
        ]["summary"]["fixes_applied"]
        == 0
    )
    assert (
        call("mjcf_fix", target="mujoco", out_dir=str(tmp_path / "edited"), apply=["dynamics"])[
            "result"
        ]["structuredContent"]["summary"]["fixes_applied"]
        == 1
    )


def test_contact_properties_even_when_objects_never_touch(tmp_path: Path) -> None:
    a, b = tmp_path / "a.xml", tmp_path / "b.xml"
    for path, mu in ((a, 0.3), (b, 0.4)):
        path.write_text(
            f'<mujoco><worldbody><geom name="a" size=".01"/><body pos="1 0 0"><joint/><geom name="b" size=".01"/></body></worldbody><contact><pair geom1="a" geom2="b" friction="{mu} {mu} .005 .0001 .0001"/></contact></mujoco>'
        )
    r = compare_models(a, b, strict=True)
    assert r.exit_code == 1 and not r.contacts["before"]
    assert [(c["element"], c["property"]) for c in r.changes] == [("pair.<pair#0>", "friction")]


def test_reference_actuator_and_end_effector(tmp_path: Path) -> None:
    a, b = tmp_path / "a.xml", tmp_path / "b.xml"
    for path, ref, gear in ((a, 0, 1), (b, 0.5, 2)):
        path.write_text(
            f'<mujoco><compiler angle="radian"/><worldbody><body name="base"><joint name="j" ref="{ref}"/><geom name="rotor" size=".05"/><site name="tip" pos=".1 0 0"/></body></worldbody><actuator><motor name="motor" joint="j" gear="{gear}"/></actuator></mujoco>'
        )
    r = compare_models(a, b, strict=True, zero_gravity=True)
    assert r.exit_code == 1 and {"qpos0", "gear"} <= {c["property"] for c in r.changes}
    assert r.motion["peak_body_delta_m"] == 0
    assert r.motion["peak_site_delta_m"] == pytest.approx(0.04948079)
    assert r.motion["peak_site"] == "tip"
    assert "tip" in r.render()


def test_compare_uses_same_effective_gravity_even_with_flag(tmp_path: Path) -> None:
    a, b = tmp_path / "on.xml", tmp_path / "off.xml"
    for path, flag in [(a, "enable"), (b, "disable")]:
        path.write_text(
            f'<mujoco><option><flag gravity="{flag}"/></option><worldbody><body name="ball"><freejoint/><geom size=".05"/></body></worldbody></mujoco>'
        )
    for before, after, gravity in [(a, b, -9.81), (b, a, 0.0)]:
        result = compare_models(before, after, strict=True)
        assert result.exit_code == 1 and result.changes[0]["property"] == "disableflags"
        assert result.motion["peak_body_delta_m"] == pytest.approx(0)
        assert result.motion["gravity"][2] == pytest.approx(gravity)
