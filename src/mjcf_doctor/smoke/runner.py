"""Smoke suite orchestration and before/after delta & regression analysis."""

from __future__ import annotations

import time
from collections.abc import Sequence

import mujoco

from mjcf_doctor.smoke.cases import (
    CASE_ALIASES,
    CASE_ORDER,
    CORE_CASE_ORDER,
    run_s1_compile_load,
    run_s2_zero_gravity,
    run_s3_resting_5s,
    run_s4_joint_sweep,
    run_s5_mjwarp_load,
)
from mjcf_doctor.types import SmokeCaseResult, SmokeDelta, SmokeSuiteResult, TargetEngine


def default_cases_for_target(target: TargetEngine) -> tuple[str, ...]:
    """Return default smoke cases (includes optional S5 probe when target is mjwarp)."""
    if target is TargetEngine.MJWARP:
        return CASE_ORDER
    return CORE_CASE_ORDER


def normalize_case_ids(cases: Sequence[str] | None) -> tuple[str, ...]:
    """Normalize shorthand (S1..S5) or full case IDs into canonical ordered tuple."""
    if not cases:
        return CASE_ORDER
    resolved: list[str] = []
    for raw in cases:
        key = raw.strip().upper()
        if key not in CASE_ALIASES:
            valid = ", ".join(sorted(CASE_ALIASES))
            raise ValueError(f"Unknown smoke case {raw!r}; valid values: {valid}")
        cid = CASE_ALIASES[key]
        if cid not in resolved:
            resolved.append(cid)
    return tuple(c for c in CASE_ORDER if c in resolved)


def run_smoke_suite(
    spec: mujoco.MjSpec,
    cases: Sequence[str] | None = None,
    *,
    require_warp: bool = False,
    warp_steps: int = 0,
) -> SmokeSuiteResult:
    """Execute requested smoke cases (S1-S5) on a spec using safe_compile copies."""
    selected = normalize_case_ids(cases)
    t0 = time.perf_counter()
    results: list[SmokeCaseResult] = []

    # Always verify S1 compile first so downstream cases can skip cleanly if uncompilable
    s1_res, compiled_model = run_s1_compile_load(spec)
    if "S1_COMPILE_LOAD" in selected:
        results.append(s1_res)

    s1_ok = s1_res.passed and compiled_model is not None

    runners = {
        "S2_ZERO_GRAVITY": ("Zero-Gravity Stability", run_s2_zero_gravity),
        "S3_RESTING_5S": ("5-Second Resting Stability", run_s3_resting_5s),
        "S4_JOINT_SWEEP": ("Joint sweep", run_s4_joint_sweep),
        "S5_MJWARP_LOAD": ("Real MuJoCo Warp CPU Load", run_s5_mjwarp_load),
    }

    for cid in selected:
        if cid == "S1_COMPILE_LOAD":
            continue
        cname, fn = runners[cid]
        if not s1_ok:
            results.append(
                SmokeCaseResult(
                    case_id=cid,
                    name=cname,
                    passed=False,
                    skipped=True,
                    reason=f"Skipped because S1_COMPILE_LOAD failed. {s1_res.reason}",
                )
            )
            continue
        try:
            if cid == "S5_MJWARP_LOAD":
                results.append(
                    run_s5_mjwarp_load(
                        spec, steps=warp_steps, required=require_warp or len(selected) == 1
                    )
                )
            else:
                results.append(fn(spec))
        except Exception as exc:
            results.append(
                SmokeCaseResult(
                    case_id=cid,
                    name=cname,
                    passed=False,
                    reason=f"Smoke execution error: {exc}",
                )
            )

    return SmokeSuiteResult(
        cases=results,
        total_duration_s=round(time.perf_counter() - t0, 4),
    )


def compute_smoke_delta(
    before: SmokeSuiteResult | None,
    after: SmokeSuiteResult | None,
) -> SmokeDelta | None:
    """Compute before/after improvements, regressions, and key metric deltas."""
    if before is None or after is None:
        return None

    newly_passed: list[str] = []
    regressions: list[str] = []

    before_map = {c.case_id: c for c in before.cases}
    after_map = {c.case_id: c for c in after.cases}

    for cid in CASE_ORDER:
        cb = before_map.get(cid)
        ca = after_map.get(cid)
        if cb is None or ca is None:
            continue
        # Ignore cases that were environment-skipped on both sides (e.g. optional S5)
        if cb.skipped and ca.skipped:
            continue
        b_pass = cb.passed and not cb.skipped
        a_pass = ca.passed and not ca.skipped
        if not b_pass and a_pass:
            newly_passed.append(cid)
        elif b_pass and not a_pass:
            regressions.append(cid)

    metric_specs = [
        ("ncon_t0", "S1_COMPILE_LOAD", "ncon_t0"),
        ("max_penetration_t0_m", "S1_COMPILE_LOAD", "max_penetration_t0_m"),
        ("s2_max_qvel", "S2_ZERO_GRAVITY", "max_abs_qvel"),
        ("s3_peak_linvel_mps", "S3_RESTING_5S", "peak_body_linvel_mps"),
        ("s3_blowup_step", "S3_RESTING_5S", "blowup_step"),
        ("s4_max_qacc", "S4_JOINT_SWEEP", "max_abs_qacc"),
    ]
    metric_deltas: dict[str, dict[str, object]] = {}
    for label, cid, key in metric_specs:
        cb = before_map.get(cid)
        ca = after_map.get(cid)
        b_val = cb.metrics.get(key) if cb is not None else None
        a_val = ca.metrics.get(key) if ca is not None else None
        if b_val is not None or a_val is not None:
            metric_deltas[label] = {"before": b_val, "after": a_val}

    return SmokeDelta(
        passed_before=before.passed,
        passed_after=after.passed,
        newly_passed=newly_passed,
        regressions=regressions,
        metric_deltas=metric_deltas,
    )
