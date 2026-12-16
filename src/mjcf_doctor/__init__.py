"""mjcf-doctor: Headless model diagnostics, experimental repairs and motion comparisons."""

from __future__ import annotations

from mjcf_doctor.compare import ComparisonReport, compare_models
from mjcf_doctor.pipeline import fix_model, inspect_model, run_smoke
from mjcf_doctor.types import (
    Change,
    DoctorReport,
    ExitCode,
    Finding,
    FixAction,
    FixConfig,
    InputModelError,
    ModelFormat,
    Severity,
    SmokeCaseResult,
    SmokeDelta,
    SmokeSuiteResult,
    TargetEngine,
)
from mjcf_doctor.version import __version__

__all__ = [
    "Change",
    "ComparisonReport",
    "DoctorReport",
    "ExitCode",
    "Finding",
    "FixAction",
    "FixConfig",
    "InputModelError",
    "ModelFormat",
    "Severity",
    "SmokeCaseResult",
    "SmokeDelta",
    "SmokeSuiteResult",
    "TargetEngine",
    "__version__",
    "compare_models",
    "fix_model",
    "inspect_model",
    "run_smoke",
]
