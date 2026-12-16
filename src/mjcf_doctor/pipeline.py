"""Shared CLI, Python and MCP model checks."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import mujoco

from mjcf_doctor.artifacts import export_verified
from mjcf_doctor.loader import LoadedModel, load_model, safe_compile
from mjcf_doctor.report.diff import write_xml_diff
from mjcf_doctor.report.json_report import write_json_report
from mjcf_doctor.report.markdown_report import write_markdown_report
from mjcf_doctor.rules import RuleContext, run_rules
from mjcf_doctor.rules.r6_mjwarp_compat import warp_profile
from mjcf_doctor.smoke import compute_smoke_delta, default_cases_for_target, run_smoke_suite
from mjcf_doctor.types import (
    DoctorReport,
    ExitCode,
    Finding,
    FixAction,
    FixConfig,
    InputMetadata,
    InputModelError,
    OutputArtifacts,
    ReportSummary,
    Severity,
    SmokeSuiteResult,
)
from mjcf_doctor.version import __version__

SCHEMA_VERSION = "1.1"
TOOL_VERSION = __version__


def _utc_now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _loader_findings(loaded: LoadedModel) -> list[Finding]:
    if not loaded.dropped_unsupported_visual_meshes:
        return []
    unique_names = sorted(set(loaded.dropped_unsupported_visual_meshes))
    return [
        Finding(
            rule_id="LOADER",
            sub_id="L1",
            severity=Severity.WARNING,
            action=FixAction.WARN,
            element="urdf.visual",
            message=(
                f"Dropped {len(loaded.dropped_unsupported_visual_meshes)} visual-only mesh "
                f"reference(s) with MuJoCo-unsupported format (e.g. .dae): {unique_names[:5]}"
                + (" ..." if len(unique_names) > 5 else "")
            ),
            before=unique_names,
            after="dropped_visual_only",
        )
    ]


def _suite(loaded: LoadedModel, cfg: FixConfig) -> SmokeSuiteResult | None:
    if not cfg.run_smoke:
        return None
    try:
        return run_smoke_suite(
            loaded.spec,
            cases=cfg.smoke_cases or default_cases_for_target(cfg.target),
            require_warp=cfg.require_warp,
            warp_steps=cfg.warp_steps,
        )
    except ValueError as exc:
        raise InputModelError(str(exc)) from exc


def _compile_issue(reason: str) -> Finding:
    return Finding("COMPILE", "C1", Severity.ERROR, FixAction.ERROR, "model", reason)


def _report(
    command: str,
    loaded: LoadedModel,
    cfg: FixConfig,
    findings: list[Finding],
    outputs: OutputArtifacts,
    before: SmokeSuiteResult | None,
    after: SmokeSuiteResult | None = None,
    *,
    assets: list[str] | None = None,
) -> DoctorReport:
    delta = compute_smoke_delta(before, after)
    suite = after if command == "fix" else before
    errors = sum(f.severity is Severity.ERROR and f.action is not FixAction.FIXED for f in findings)
    warnings = sum(
        f.severity is Severity.WARNING and f.action is not FixAction.FIXED for f in findings
    )
    fixes = sum(f.action is FixAction.FIXED for f in findings)
    failed = suite is not None and not suite.all_passed
    if failed or (delta and delta.regressions):
        code = ExitCode.SMOKE_FAILED
    elif errors or (cfg.strict and warnings):
        code = ExitCode.UNRESOLVED_ERRORS
    else:
        code = ExitCode.OK
    simulation_warnings = sum(len(c.warnings) for c in suite.cases) if suite else 0
    probe = suite.get_case("S5_MJWARP_LOAD") if suite else None
    warp = "not_requested"
    if probe:
        if probe.skipped:
            warp = "not_verified"
        elif not probe.passed:
            warp = "failed"
        elif probe.metrics.get("completed_steps", 0):
            warp = "stepped_cpu"
        else:
            warp = "loaded_cpu"
    check = {
        "mujoco_version": mujoco.__version__,
        "warp_profile": warp_profile(cfg.warp_profile) if cfg.target.value == "mjwarp" else None,
        "warp": warp,
        "gpu_tested": False,
        "smoke_warnings": simulation_warnings,
        "reloaded": bool(outputs.fixed_xml) if command == "fix" else None,
        "bundled_assets": assets or [],
        "approved_changes": sorted(item.value for item in cfg.apply),
        "convex_decomp": cfg.convex_decomp,
        "review_required": bool(
            warnings
            or errors
            or fixes
            or failed
            or simulation_warnings
            or not suite
            or suite.executed < suite.total
            or warp == "not_verified"
        ),
    }
    status = "pass" if code == ExitCode.OK else "fail"
    if code == ExitCode.OK and check["review_required"]:
        status = "review"
    summary = ReportSummary(
        status,
        errors,
        warnings,
        fixes,
        before.passed if before else None,
        after.passed if after else None,
        len(delta.regressions) if delta else 0,
    )
    report = DoctorReport(
        SCHEMA_VERSION,
        TOOL_VERSION,
        _utc_now_iso(),
        command,
        cfg.target,
        InputMetadata(str(loaded.input_path), loaded.model_format, loaded.sha256),
        outputs,
        summary,
        findings,
        before,
        after,
        delta,
        code,
        check,
    )
    if outputs.report_json:
        write_json_report(Path(outputs.report_json), report)
    if outputs.report_md:
        write_markdown_report(Path(outputs.report_md), report)
    return report


def _paths(
    input_path: Path, json_path: Path | str | None, md_path: Path | str | None
) -> OutputArtifacts:
    names = [Path(p).resolve() for p in (json_path, md_path) if p]
    if input_path in names or len(set(names)) != len(names):
        raise InputModelError("Model and report paths must be distinct.")
    return OutputArtifacts(
        report_json=str(Path(json_path).resolve()) if json_path else None,
        report_md=str(Path(md_path).resolve()) if md_path else None,
    )


def inspect_model(
    input_path: Path | str,
    config: FixConfig | None = None,
    *,
    json_path: Path | str | None = None,
    md_path: Path | str | None = None,
) -> DoctorReport:
    """Read-only diagnostics, including compilation when simulations are disabled."""
    cfg = config or FixConfig()
    loaded = load_model(input_path, package_paths=cfg.package_paths)
    outputs = _paths(loaded.input_path, json_path, md_path)
    before = _suite(loaded, cfg)
    findings = _loader_findings(loaded) + run_rules(
        RuleContext(loaded, loaded.spec, cfg, apply_fixes=False)
    )
    if not before or before.get_case("S1_COMPILE_LOAD") is None:
        try:
            safe_compile(loaded.spec)
        except Exception as exc:
            findings.append(_compile_issue(f"Compilation failed: {exc}"))
    elif not before.get_case("S1_COMPILE_LOAD").passed and not any(
        f.action == FixAction.ERROR for f in findings
    ):
        findings.append(_compile_issue(before.get_case("S1_COMPILE_LOAD").reason))
    return _report("inspect", loaded, cfg, findings, outputs, before)


def fix_model(
    input_path: Path | str, out_dir: Path | str | None = None, config: FixConfig | None = None
) -> DoctorReport:
    """Create a reviewable copy. Export only a candidate that actually reloads."""
    cfg = config or FixConfig()
    loaded = load_model(input_path, package_paths=cfg.package_paths)
    stem = loaded.input_path.stem
    directory = (
        Path(out_dir) if out_dir is not None else Path.cwd() / "mjcf_doctor_out" / stem
    ).resolve()
    if directory.exists() and not directory.is_dir():
        raise InputModelError(f"Not an output directory: {directory}")
    directory.mkdir(parents=True, exist_ok=True)
    outputs = _paths(loaded.input_path, directory / "report.json", directory / "report.md")
    fixed = directory / f"{stem}_fixed.xml"
    patch = directory / "diff.patch"
    if loaded.input_path in (fixed.resolve(), patch.resolve()):
        raise InputModelError("The output would overwrite the input.")
    before = _suite(loaded, cfg)
    ctx = RuleContext(loaded, loaded.spec, cfg, apply_fixes=True, out_dir=directory)
    findings = _loader_findings(loaded) + run_rules(ctx)
    after = None
    assets = []
    if not any(f.action is FixAction.ERROR for f in findings):
        try:
            reloaded, text, assets = export_verified(loaded, fixed)
        except (ValueError, RuntimeError, OSError, InputModelError) as exc:
            findings.append(
                _compile_issue(f"Export or reload failed. No candidate published. {exc}")
            )
        else:
            outputs.fixed_xml = str(fixed)
            if assets:
                outputs.meshes_dir = str(directory / "meshes")
            write_xml_diff(
                patch,
                loaded.baseline_xml,
                text,
                from_label=f"{stem}_baseline.xml",
                to_label=fixed.name,
            )
            outputs.diff_patch = str(patch)
            after = _suite(reloaded, cfg)
    if not outputs.fixed_xml:
        if fixed.exists():
            findings.append(
                Finding(
                    "EXPORT",
                    "E1",
                    Severity.WARNING,
                    FixAction.WARN,
                    fixed.name,
                    "A candidate from an earlier run is still present. It does not belong to this report. Use a fresh output directory.",
                )
            )
        for f in findings:
            if f.action is FixAction.FIXED:
                f.action = FixAction.SKIPPED
                f.severity = Severity.WARNING
                f.message = "Discarded draft change. " + f.message
    return _report("fix", loaded, cfg, findings, outputs, before, after, assets=assets)


def run_smoke(
    input_path: Path | str,
    config: FixConfig | None = None,
    *,
    json_path: Path | str | None = None,
    md_path: Path | str | None = None,
) -> DoctorReport:
    """Run only the requested simulations and report any lossy import."""
    cfg = config or FixConfig()
    if not cfg.run_smoke:
        raise InputModelError("run_smoke requires smoke checks to be enabled.")
    loaded = load_model(input_path, package_paths=cfg.package_paths)
    outputs = _paths(loaded.input_path, json_path, md_path)
    return _report("smoke", loaded, cfg, _loader_findings(loaded), outputs, _suite(loaded, cfg))
