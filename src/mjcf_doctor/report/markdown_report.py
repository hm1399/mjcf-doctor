"""Concise, scannable Markdown health report generator."""

from __future__ import annotations

from pathlib import Path

from mjcf_doctor.types import DoctorReport, SmokeSuiteResult


def _cell(value: object) -> str:
    return " ".join(str(value).split()).replace("|", "\\|")


def _smoke_status_label(passed: bool, skipped: bool) -> str:
    if skipped:
        return "SKIP"
    return "PASS" if passed else "FAIL"


def _render_smoke_table(
    before: SmokeSuiteResult | None,
    after: SmokeSuiteResult | None,
) -> list[str]:
    lines: list[str] = []
    if before is not None and after is not None:
        lines.append("| Case | Before | After | Key Metrics / Reason |")
        lines.append("| :--- | :---: | :---: | :--- |")
        after_map = {c.case_id: c for c in after.cases}
        for cb in before.cases:
            ca = after_map.get(cb.case_id)
            b_lbl = _smoke_status_label(cb.passed, cb.skipped)
            a_lbl = _smoke_status_label(ca.passed, ca.skipped) if ca is not None else "-"
            detail = (ca.reason if ca and ca.reason else cb.reason) or "OK"
            if ca and ca.passed and not ca.skipped and ca.metrics:
                key_items = [
                    f"{k}={v:.6g}" if isinstance(v, float) else f"{k}={v}"
                    for k, v in ca.metrics.items()
                    if v is not None and k not in ("steps", "dt", "self_contact_joints")
                ][:4]
                detail = ", ".join(key_items) if key_items else "OK"
            if cb.reason and ca and cb.reason != ca.reason:
                detail = f"Original ({b_lbl}) {cb.reason}. Saved ({a_lbl}) {detail}"
            lines.append(f"| `{cb.case_id}` | {b_lbl} | {a_lbl} | {_cell(detail)} |")
    else:
        suite = after or before
        if suite is not None:
            lines.append("| Case | Status | Duration (s) | Details |")
            lines.append("| :--- | :---: | :---: | :--- |")
            for c in suite.cases:
                lbl = _smoke_status_label(c.passed, c.skipped)
                detail = _cell(c.reason or "OK")
                lines.append(f"| `{c.case_id}` | {lbl} | {c.duration_s:.3f} | {detail} |")
    return lines


def render_markdown_report(report: DoctorReport) -> str:
    """Render concise Markdown health report suitable for humans and PR artifacts."""
    s = report.summary
    lines: list[str] = [
        f"# mjcf-doctor Health Report (`{report.command}`)",
        "",
        f"- **Status** `{s.status.upper()}` (exit code `{int(report.exit_code)}`)",
        f"- **Input** `{report.input.path}` (`{report.input.format.value}`)",
        f"- **Target** `{report.target.value}`",
        f"- **Findings** {s.fixes_applied} fixed · {s.warnings} warnings · {s.errors} unresolved errors",
    ]

    for label, suite in (
        ("Baseline" if report.command == "fix" else "Model", report.smoke_before),
        ("Saved candidate", report.smoke_after),
    ):
        if suite:
            detail = f"{suite.passed}/{suite.executed} passed" if suite.executed else "not run"
            lines.append(f"- **{label}** {detail}, {suite.total - suite.executed} skipped")
    lines.append("")
    v = report.verification
    lines.append(
        f"**MuJoCo** {v.get('mujoco_version', 'unknown')} · **Warp** {v.get('warp', 'not_requested')} · **GPU** not tested"
    )
    if report.command == "inspect":
        lines.append("No changes applied. Suggested values are proposals.")
    if report.command == "fix":
        lines.append(
            "Candidate reloaded from disk. Review all physical edits."
            if v.get("reloaded")
            else "No candidate exported."
        )
    if report.smoke_before is None:
        lines.append("Smoke checks were not run.")
    lines.append("")
    # Artifacts section
    artifact_rows = [
        ("Candidate MJCF", report.outputs.fixed_xml),
        ("Bundled assets", report.outputs.meshes_dir),
        ("XML Diff", report.outputs.diff_patch),
        ("JSON Report", report.outputs.report_json),
        ("Markdown Report", report.outputs.report_md),
    ]
    present_artifacts = [(label, p) for label, p in artifact_rows if p]
    if present_artifacts:
        lines.append("## Outputs")
        for label, p in present_artifacts:
            lines.append(f"- **{label}** `{p}`")
        lines.append("")

    # Smoke section
    if report.smoke_before is not None or report.smoke_after is not None:
        lines.append("## Headless Physics Smoke Tests")
        lines.extend(_render_smoke_table(report.smoke_before, report.smoke_after))
        current = report.smoke_after or report.smoke_before
        for case in current.cases:
            for warning in case.warnings:
                lines.append(f"\n- **{case.case_id}** {_cell(warning)}")
            if case.case_id == "S5_MJWARP_LOAD" and case.metrics.get("mjwarp_available"):
                lines.append(
                    f"\nWarp CPU · mujoco-warp {case.metrics['mjwarp_version']} · warp-lang {case.metrics['warp_version']} · {case.metrics['completed_steps']} steps"
                )
        if report.smoke_delta is not None:
            if report.smoke_delta.newly_passed:
                lines.append(f"\n- **Newly Passed** {', '.join(report.smoke_delta.newly_passed)}")
            if report.smoke_delta.regressions:
                lines.append(f"- **Regressions** {', '.join(report.smoke_delta.regressions)}")
        lines.append("")

    # Findings section
    lines.append("## Rule Findings")
    if not report.findings:
        lines.append(
            "No rule findings."
            if report.command != "smoke"
            else "Standalone smoke runs do not run static rules."
        )
    else:
        lines.append("| Rule | Sub | Severity | Action | Element | Message | Opt-in |")
        lines.append("| :--- | :--- | :--- | :--- | :--- | :--- | :--- |")
        order = {"error": 0, "warning": 1, "info": 2}
        for f in sorted(
            report.findings,
            key=lambda item: (item.action.value == "fixed", order[item.severity.value]),
        ):
            msg = _cell(f.message)
            lines.append(
                f"| `{f.rule_id}` | `{f.sub_id}` | {f.severity.value} | `{f.action.value}` | `{_cell(f.element)}` | {msg} | {f.opt_in or ''} |"
            )
    lines.append("")
    return "\n".join(lines)


def write_markdown_report(path: Path, report: DoctorReport) -> Path:
    """Write report.md to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_markdown_report(report), encoding="utf-8")
    return path
