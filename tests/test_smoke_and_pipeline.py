"""End-to-end headless smoke, pipeline idempotency, report schema, and CLI exit code tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mjcf_doctor.cli import main as cli_main
from mjcf_doctor.pipeline import fix_model, inspect_model, run_smoke
from mjcf_doctor.types import ExitCode, FixConfig, TargetEngine


@pytest.mark.smoke
def test_fix_broken_arm_urdf_before_after_and_idempotency(
    fixtures_dir: Path, tmp_path: Path
) -> None:
    out1 = tmp_path / "run1"
    config = FixConfig(target=TargetEngine.MUJOCO, apply={"limits", "inertia", "contacts"})
    report1 = fix_model(fixtures_dir / "broken_arm.urdf", out_dir=out1, config=config)

    assert report1.exit_code is ExitCode.OK
    assert report1.summary.status == "review"
    assert report1.summary.errors == 0
    assert report1.summary.fixes_applied >= 4
    assert report1.smoke_before is not None
    assert report1.smoke_after is not None
    # Before fix: S1 fails due to zero mass + non-PD inertia; After fix: 4/4 pass!
    assert report1.smoke_before.passed == 0
    assert report1.smoke_after.passed == 4
    assert report1.smoke_delta is not None
    assert report1.smoke_delta.regressions == []
    assert "S1_COMPILE_LOAD" in report1.smoke_delta.newly_passed

    # Verify all generated artifacts & JSON schema_version 1.1
    fixed_xml = Path(report1.outputs.fixed_xml or "")
    diff_patch = Path(report1.outputs.diff_patch or "")
    report_json = Path(report1.outputs.report_json or "")
    report_md = Path(report1.outputs.report_md or "")
    assert fixed_xml.is_file()
    assert diff_patch.is_file()
    assert report_json.is_file()
    assert report_md.is_file()

    payload = json.loads(report_json.read_text(encoding="utf-8"))
    assert payload["schema_version"] == "1.1"
    assert payload["exit_code"] == 0
    assert payload["summary"]["smoke_after_passed"] == 4
    assert "mjcf-doctor Health Report" in report_md.read_text(encoding="utf-8")

    # Idempotency check: second fix on fixed_xml yields 0 fixes, 0 errors, empty diff.patch!
    out2 = tmp_path / "run2"
    report2 = fix_model(fixed_xml, out_dir=out2, config=config)
    assert report2.exit_code is ExitCode.OK
    assert report2.summary.fixes_applied == 0
    assert report2.summary.errors == 0
    assert report2.smoke_after is not None and report2.smoke_after.passed == 4
    assert Path(report2.outputs.diff_patch or "").read_text(encoding="utf-8") == ""


@pytest.mark.smoke
def test_fix_floating_dummy_root_with_synthetic_floor(fixtures_dir: Path, tmp_path: Path) -> None:
    out_dir = tmp_path / "float_out"
    report = fix_model(
        fixtures_dir / "floating_dummy_root.xml",
        out_dir=out_dir,
        config=FixConfig(target=TargetEngine.MUJOCO, apply={"topology"}),
    )

    assert report.exit_code is ExitCode.OK
    assert report.smoke_before is not None and report.smoke_before.passed == 0
    assert report.smoke_after is not None and report.smoke_after.passed == 4
    s3 = report.smoke_after.get_case("S3_RESTING_5S")
    assert s3 is not None
    # Floating model had no plane -> S3 injected synthetic floor in test copy only
    assert s3.metrics["synthetic_floor_z"] is not None
    fixed_text = Path(report.outputs.fixed_xml or "").read_text(encoding="utf-8")
    assert "__mjcf_doctor_synthetic_floor__" not in fixed_text


@pytest.mark.smoke
def test_cli_exit_codes_and_commands(fixtures_dir: Path, tmp_path: Path) -> None:
    # Exit 2: missing file
    assert cli_main(["inspect", str(tmp_path / "missing.xml")]) == int(ExitCode.INPUT_ERROR)

    # Exit 3: smoke on uncompilable broken_arm.urdf
    smoke_json = tmp_path / "smoke.json"
    code_smoke = cli_main(
        ["smoke", str(fixtures_dir / "broken_arm.urdf"), "--json", str(smoke_json)]
    )
    assert code_smoke == int(ExitCode.SMOKE_FAILED)
    assert smoke_json.is_file()

    # Exit 0: fix broken_mjwarp.xml
    out_mjwarp = tmp_path / "mjwarp_out"
    code_fix = cli_main(
        [
            "fix",
            str(fixtures_dir / "broken_mjwarp.xml"),
            "-o",
            str(out_mjwarp),
            "--apply",
            "warp",
            "--apply",
            "margins",
        ]
    )
    assert code_fix == int(ExitCode.OK)

    # Exit 1: inspect --strict on model with remaining warnings
    fixed_mjwarp = out_mjwarp / "broken_mjwarp_fixed.xml"
    code_strict = cli_main(["inspect", str(fixed_mjwarp), "--strict", "--no-smoke"])
    assert code_strict == int(ExitCode.UNRESOLVED_ERRORS)

    # Exit 0: standalone run_smoke on fixed model
    smoke_ok = run_smoke(fixed_mjwarp, FixConfig(target=TargetEngine.MUJOCO))
    assert smoke_ok.exit_code is ExitCode.OK
    assert smoke_ok.smoke_before is not None and smoke_ok.smoke_before.passed == 4

    # inspect_model with --target mujoco cleanly passes fixed model
    insp = inspect_model(fixed_mjwarp, FixConfig(target=TargetEngine.MUJOCO, strict=False))
    assert insp.exit_code is ExitCode.OK


@pytest.mark.unit
def test_s5_mjwarp_load_skip_and_mocked_pass_fail(
    fixtures_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import contextlib
    import sys
    import types

    from mjcf_doctor.loader import load_model
    from mjcf_doctor.smoke.cases import run_s5_mjwarp_load

    loaded = load_model(fixtures_dir / "broken_mjwarp.xml")

    # 1. Without mujoco_warp installed: skipped without claiming success (does not fail suite)
    monkeypatch.setitem(sys.modules, "mujoco_warp", None)
    res_skip = run_s5_mjwarp_load(loaded.spec)
    assert res_skip.skipped is True
    assert res_skip.passed is False
    assert res_skip.metrics["mjwarp_available"] is False

    # 2. With mocked mujoco_warp + warp passing
    fake_wp = types.ModuleType("warp")
    fake_wp.config = types.SimpleNamespace(quiet=False)  # type: ignore[attr-defined]
    fake_wp.init = lambda: None  # type: ignore[attr-defined]
    fake_wp.ScopedDevice = lambda _dev: contextlib.nullcontext()  # type: ignore[attr-defined]

    fake_mjw = types.ModuleType("mujoco_warp")
    fake_mjw.__version__ = "3.8.1-mock"  # type: ignore[attr-defined]
    fake_mjw.put_model = lambda _m: object()  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "warp", fake_wp)
    monkeypatch.setitem(sys.modules, "mujoco_warp", fake_mjw)
    res_ok = run_s5_mjwarp_load(loaded.spec)
    assert res_ok.skipped is False
    assert res_ok.passed is True
    assert res_ok.metrics["mjwarp_version"] == "3.8.1-mock"

    # 3. With mocked mujoco_warp raising NotImplementedError
    def _boom(_m: object) -> None:
        raise NotImplementedError("PGS solver unsupported")

    fake_mjw.put_model = _boom  # type: ignore[attr-defined]
    res_fail = run_s5_mjwarp_load(loaded.spec)
    assert res_fail.skipped is False
    assert res_fail.passed is False
    assert "PGS solver unsupported" in res_fail.reason


@pytest.mark.unit
def test_warp_output_settings_restored_after_failure() -> None:
    from types import SimpleNamespace

    from mjcf_doctor.smoke.cases import _quiet_warp

    for key, initial, expected in (("log_level", 20, 30), ("quiet", False, True)):
        wp = SimpleNamespace(config=SimpleNamespace(**{key: initial}), LOG_WARNING=30)
        with pytest.raises(RuntimeError), _quiet_warp(wp):
            assert getattr(wp.config, key) == expected
            raise RuntimeError("loader error")
        assert getattr(wp.config, key) == initial
