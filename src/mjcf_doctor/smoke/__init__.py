"""Headless CPU MuJoCo physics smoke test suite (S1-S5)."""

from __future__ import annotations

from mjcf_doctor.smoke.cases import CASE_ALIASES, CASE_ORDER, CORE_CASE_ORDER
from mjcf_doctor.smoke.runner import (
    compute_smoke_delta,
    default_cases_for_target,
    normalize_case_ids,
    run_smoke_suite,
)

__all__ = [
    "CASE_ALIASES",
    "CASE_ORDER",
    "CORE_CASE_ORDER",
    "compute_smoke_delta",
    "default_cases_for_target",
    "normalize_case_ids",
    "run_smoke_suite",
]
