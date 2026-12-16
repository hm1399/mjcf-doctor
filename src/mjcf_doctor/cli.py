"""Command-line interface for mjcf-doctor (inspect | fix | smoke | compare)."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from mjcf_doctor.compare import compare_models
from mjcf_doctor.pipeline import TOOL_VERSION, fix_model, inspect_model, run_smoke
from mjcf_doctor.rules import VALID_RULE_IDS
from mjcf_doctor.smoke import normalize_case_ids
from mjcf_doctor.types import (
    Change,
    DoctorReport,
    ExitCode,
    FixAction,
    FixConfig,
    InputModelError,
    Severity,
    TargetEngine,
)


def _parse_package_paths(items: Sequence[str] | None) -> dict[str, Path]:
    mapping: dict[str, Path] = {}
    for item in items or ():
        if "=" not in item:
            raise InputModelError(f"Invalid --package-path {item!r}; expected PKG=DIR format.")
        pkg, dir_str = item.split("=", 1)
        pkg = pkg.strip()
        dir_str = dir_str.strip()
        if not pkg or not dir_str:
            raise InputModelError(
                f"Invalid --package-path {item!r}; both PKG and DIR must be non-empty."
            )
        mapping[pkg] = Path(dir_str).resolve()
    return mapping


def _add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("input", help="Path to input URDF or MJCF file.")
    parser.add_argument(
        "--target",
        choices=[e.value for e in TargetEngine],
        default=TargetEngine.MJWARP.value,
        help="Target engine compatibility rules (default: mjwarp).",
    )
    parser.add_argument(
        "--package-path",
        action="append",
        default=[],
        metavar="PKG=DIR",
        help="Map ROS package://<PKG>/... URIs to local directory DIR (repeatable).",
    )


def _warp_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--require-warp",
        action="store_true",
        help="Fail when the optional CPU Warp probe cannot run.",
    )
    parser.add_argument(
        "--warp-steps",
        type=int,
        default=0,
        metavar="N",
        help="Run N synchronized CPU Warp steps after loading. Requires Warp.",
    )
    parser.add_argument(
        "--warp-profile",
        choices=("auto", "3.8.1", "4.x"),
        default="auto",
        help="Static rules only. Auto selects the installed version or the shared checks.",
    )


def _parse_effort(items: Sequence[str]) -> dict[str, float]:
    effort = {}
    for item in items:
        name, sep, value = item.partition("=")
        if not sep or not name or name in effort:
            raise InputModelError("Use one --effort JOINT=VALUE per named hinge or slide.")
        try:
            effort[name] = float(value)
        except ValueError as exc:
            raise InputModelError(f"Invalid joint effort {item!r}") from exc
    return effort


def build_parser() -> argparse.ArgumentParser:
    """Build stdlib argparse CLI parser matching docs/ARCHITECTURE.md."""
    parser = argparse.ArgumentParser(
        prog="mjcf-doctor",
        description="Inspect robot models, test MuJoCo and compare physical behavior.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {TOOL_VERSION}")

    sub = parser.add_subparsers(dest="command", required=True)

    # inspect
    p_inspect = sub.add_parser("inspect", help="Read-only audit + baseline smoke tests.")
    _add_common_args(p_inspect)
    p_inspect.add_argument("--no-smoke", action="store_true", help="Skip physics smoke tests.")
    p_inspect.add_argument("--json", dest="json_path", metavar="PATH", help="Write JSON report.")
    p_inspect.add_argument("--md", dest="md_path", metavar="PATH", help="Write Markdown report.")
    p_inspect.add_argument(
        "--strict",
        action="store_true",
        help="Exit with code 1 if any warning or error finding is detected.",
    )

    # fix
    p_fix = sub.add_parser("fix", help="Write an experimental candidate and verify its saved XML.")
    _add_common_args(p_fix)
    p_fix.add_argument(
        "-o",
        "--out-dir",
        metavar="DIR",
        help="Output directory (default: ./mjcf_doctor_out/<stem>/).",
    )
    p_fix.add_argument(
        "--apply",
        action="append",
        default=[],
        choices=[c.value for c in Change],
        help="Approve a class of changes. Repeat for additional classes.",
    )
    split = p_fix.add_mutually_exclusive_group()
    split.add_argument(
        "--convex-decomp",
        action="store_true",
        help="Opt into potentially expensive CoACD mesh splitting.",
    )
    split.add_argument(
        "--no-convex-decomp",
        action="store_true",
        help="Keep the original collision meshes (default).",
    )
    p_fix.add_argument(
        "--coacd-max-faces",
        type=int,
        default=20000,
        help="Skip CoACD on collision meshes above this face count; 0=unlimited (default: 20000).",
    )
    p_fix.add_argument(
        "--default-armature",
        type=float,
        default=0.01,
        help="Fallback armature for R4 on non-free joints with 0 armature (default: 0.01).",
    )
    p_fix.add_argument(
        "--default-damping",
        type=float,
        default=0.1,
        help="Fallback damping for R4 on non-free joints with 0 damping (default: 0.1).",
    )
    p_fix.add_argument(
        "--disable-rule",
        action="append",
        default=[],
        metavar="RULE_ID",
        help=f"Disable rule by ID (valid: {', '.join(sorted(VALID_RULE_IDS))}).",
    )
    p_fix.add_argument("--no-smoke", action="store_true", help="Skip physics smoke tests.")

    # smoke
    p_smoke = sub.add_parser("smoke", help="Run standalone headless physics smoke suite.")
    _add_common_args(p_smoke)
    p_smoke.add_argument(
        "--cases",
        default=None,
        help="Comma-separated smoke cases (default: S1,S2,S3,S4,S5 for mjwarp; S1..S4 for mujoco).",
    )
    p_smoke.add_argument("--json", dest="json_path", metavar="PATH", help="Write JSON report.")
    p_smoke.add_argument("--md", dest="md_path", metavar="PATH", help="Write Markdown report.")

    for command in (p_fix, p_smoke, p_inspect):
        _warp_options(command)
        command.add_argument(
            "--verbose",
            action="store_true",
            help="Show all findings, including informational entries.",
        )

    compare = sub.add_parser("compare", help="Compare compiled properties and matched motion.")
    compare.add_argument("before")
    compare.add_argument("after")
    compare.add_argument("--package-path", action="append", default=[], metavar="PKG=DIR")
    compare.add_argument(
        "--seconds", type=float, default=0.1, help="Simulation time (default 0.1 s)."
    )
    compare.add_argument(
        "--zero-gravity", action="store_true", help="Set both gravity vectors to zero."
    )
    compare.add_argument(
        "--effort",
        action="append",
        default=[],
        metavar="JOINT=VALUE",
        help="Constant hinge torque in N m or slide force in N. Repeat for multiple joints.",
    )
    compare.add_argument(
        "--strict",
        action="store_true",
        help="Exit 1 on detected differences or incomplete comparison.",
    )
    compare.add_argument("--json", dest="json_path", metavar="PATH")
    compare.add_argument("--md", dest="md_path", metavar="PATH")
    compare.add_argument("--verbose", action="store_true")
    return parser


def _print_cli_summary(report: DoctorReport, verbose: bool = False) -> None:
    s = report.summary
    print(
        f"{Path(report.input.path).name}    {s.status.upper()}    {report.command} / {report.target.value}    exit {int(report.exit_code)}"
    )
    if report.command != "smoke":
        print(
            f"  Rules    {s.errors} unresolved errors, {s.warnings} warnings, edits {s.fixes_applied}"
        )
    for label, suite in (
        ("Baseline" if report.command == "fix" else "Model", report.smoke_before),
        ("Saved", report.smoke_after),
    ):
        if suite is None:
            continue
        core = [c for c in suite.cases if c.case_id[:2] != "S5"]
        if core:
            executed = sum(not c.skipped for c in core)
            passed = sum(c.passed and not c.skipped for c in core)
            message = f"{passed}/{executed} passed" if executed else "NOT RUN"
            if len(core) > executed:
                message += f", {len(core) - executed} skipped"
            print(f"  {label} MuJoCo CPU    {message}")
        for case in suite.cases:
            if case.case_id == "S5_MJWARP_LOAD":
                result = "SKIPPED" if case.skipped else ("PASS" if case.passed else "FAIL")
                print(
                    f"  {label} Warp CPU    {result}    {case.metrics.get('completed_steps', 0)} steps    {case.reason}".rstrip()
                )
            elif not case.passed:
                print(
                    f"    {case.case_id[:2]}  {case.name}    {'SKIPPED ' if case.skipped else ''}{' '.join(case.reason.split())}"
                )
            if verbose:
                for warn in case.warnings:
                    print(f"    {warn}")
    if report.smoke_before is None:
        print("  Smoke checks    NOT RUN")
    if report.target is TargetEngine.MJWARP and report.command != "smoke":
        print(f"  Warp rules    {report.verification['warp_profile']}    GPU not tested")
    if not verbose and report.verification.get("smoke_warnings"):
        print(f"  Simulation warnings    {report.verification['smoke_warnings']} (use --verbose)")
    order = {Severity.ERROR: 0, Severity.WARNING: 1, Severity.INFO: 2}
    items = sorted(report.findings, key=lambda f: (f.action is FixAction.FIXED, order[f.severity]))
    # Retain explicit edits even when the unchanged value was only informational.
    visible = [f for f in items if f.severity is not Severity.INFO or f.action == FixAction.FIXED]
    shown = items if verbose else visible[:8]
    for f in shown:
        status = (
            f.action.value if f.action in (FixAction.SKIPPED, FixAction.FIXED) else f.severity.value
        )
        tip = f"  [{f.opt_in}]" if f.opt_in and f.action is not FixAction.FIXED else ""
        print(
            f"  {status.upper():7} {f.sub_id:5} {f.element}    {' '.join(f.message.split())}{tip}"
        )
    if len(items) > len(shown):
        print(f"  Additional findings    {len(items) - len(shown)} (use --verbose)")
    if report.command == "fix":
        if report.outputs.fixed_xml:
            print(f"  Reloaded candidate    {report.outputs.fixed_xml}")
            if s.status != "pass":
                print("  Review the changes and verification results before using this model.")
        else:
            print("  No candidate exported. Resolve blocking findings first.")
    elif report.command == "inspect":
        print("  No changes applied.")
    for path in (report.outputs.report_md, report.outputs.report_json):
        if path:
            print(f"  Report    {path}")


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning deterministic integer ExitCode."""
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else int(ExitCode.INPUT_ERROR)
        return code

    try:
        package_paths = _parse_package_paths(args.package_path)
        if args.command == "compare":
            comparison = compare_models(
                args.before,
                args.after,
                package_paths=package_paths,
                seconds=args.seconds,
                zero_gravity=args.zero_gravity,
                effort=_parse_effort(args.effort),
                strict=args.strict,
                json_path=args.json_path,
                md_path=args.md_path,
            )
            print(comparison.render(limit=None if args.verbose else 8), end="")
            return int(comparison.exit_code)
        target = TargetEngine(args.target)
        warp = {
            "warp_steps": args.warp_steps,
            "require_warp": args.require_warp,
            "warp_profile": args.warp_profile,
        }

        if args.command == "inspect":
            cfg = FixConfig(
                target=target,
                **warp,
                package_paths=package_paths,
                run_smoke=not args.no_smoke,
                strict=bool(args.strict),
            )
            report = inspect_model(
                args.input,
                cfg,
                json_path=args.json_path,
                md_path=args.md_path,
            )
        elif args.command == "fix":
            disabled = {r.strip() for r in args.disable_rule if r.strip()}
            unknown = disabled - VALID_RULE_IDS
            if unknown:
                raise InputModelError(
                    f"Unknown --disable-rule ID(s): {sorted(unknown)}. "
                    f"Valid: {sorted(VALID_RULE_IDS)}"
                )
            cfg = FixConfig(
                target=target,
                **warp,
                package_paths=package_paths,
                convex_decomp=args.convex_decomp,
                apply=frozenset(args.apply),
                coacd_max_faces=int(args.coacd_max_faces),
                default_armature=float(args.default_armature),
                default_damping=float(args.default_damping),
                disabled_rules=disabled,
                run_smoke=not args.no_smoke,
            )
            report = fix_model(args.input, out_dir=args.out_dir, config=cfg)
        elif args.command == "smoke":
            cases: tuple[str, ...] | None = None
            if args.cases is not None:
                raw_cases = [c for c in str(args.cases).split(",") if c.strip()]
                try:
                    if not raw_cases:
                        raise ValueError("Select at least one case.")
                    cases = normalize_case_ids(raw_cases)
                except ValueError as exc:
                    raise InputModelError(str(exc)) from exc
            cfg = FixConfig(
                target=target,
                **warp,
                package_paths=package_paths,
                smoke_cases=cases,
            )
            report = run_smoke(
                args.input,
                cfg,
                json_path=args.json_path,
                md_path=args.md_path,
            )
        else:
            raise InputModelError(f"Unsupported command: {args.command}")

        _print_cli_summary(report, args.verbose)
        return int(report.exit_code)

    except InputModelError as exc:
        print(f"[mjcf-doctor] INPUT ERROR: {exc}", file=sys.stderr)
        return int(ExitCode.INPUT_ERROR)
    except Exception as exc:
        print(f"[mjcf-doctor] INTERNAL ERROR: {exc}", file=sys.stderr)
        return int(ExitCode.INTERNAL_ERROR)


if __name__ == "__main__":
    raise SystemExit(main())
