"""Core data structures, enums, configuration, and JSON serialization for mjcf-doctor."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from enum import IntEnum, StrEnum
from pathlib import Path
from typing import Any


class TargetEngine(StrEnum):
    """Target simulation engine for compatibility rules."""

    MUJOCO = "mujoco"
    MJWARP = "mjwarp"


class Change(StrEnum):
    """Opt-in changes that can alter model behavior."""

    LIMITS = "limits"
    TOPOLOGY = "topology"
    INERTIA = "inertia"
    CONTACTS = "contacts"
    DYNAMICS = "dynamics"
    WARP = "warp"
    FRICTION = "friction"
    MARGINS = "margins"


class ModelFormat(StrEnum):
    """Detected input model format."""

    URDF = "urdf"
    MJCF = "mjcf"


class Severity(StrEnum):
    """Severity level of a diagnostic finding."""

    ERROR = "error"
    WARNING = "warning"
    INFO = "info"


class FixAction(StrEnum):
    """Outcome action taken for a diagnostic finding."""

    FIXED = "fixed"
    WARN = "warn"
    ERROR = "error"
    SKIPPED = "skipped"
    INFO = "info"


class ExitCode(IntEnum):
    """Deterministic CLI exit codes per docs/ARCHITECTURE.md."""

    OK = 0
    UNRESOLVED_ERRORS = 1
    INPUT_ERROR = 2
    SMOKE_FAILED = 3
    INTERNAL_ERROR = 4


class InputModelError(Exception):
    """Raised on invalid input files, malformed XML, or unresolved assets (exit code 2)."""


@dataclass(slots=True)
class FixConfig:
    """Configuration controlling inspect, fix, and smoke operations."""

    target: TargetEngine = TargetEngine.MJWARP
    package_paths: dict[str, Path] = field(default_factory=dict)
    convex_decomp: bool = False
    coacd_max_faces: int = 20000
    coacd_threshold: float = 0.05
    coacd_max_convex_hull: int = 16
    coacd_resolution: int = 2000
    coacd_mcts_nodes: int = 20
    coacd_mcts_iterations: int = 150
    coacd_max_ch_vertex: int = 256
    coacd_seed: int = 0
    default_armature: float = 0.01
    default_damping: float = 0.1
    disabled_rules: set[str] = field(default_factory=set)
    run_smoke: bool = True
    smoke_cases: tuple[str, ...] | None = None
    strict: bool = False
    apply: frozenset[Change] = field(default_factory=frozenset)
    require_warp: bool = False
    warp_steps: int = 0
    warp_profile: str = "auto"

    def __post_init__(self) -> None:
        try:
            self.target = TargetEngine(self.target)
            self.apply = frozenset(Change(x) for x in self.apply)
        except (ValueError, TypeError) as exc:
            raise InputModelError(f"Invalid repair policy: {exc}") from exc
        for name in ("default_armature", "default_damping"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise InputModelError(f"{name} must be finite and non-negative")
        if self.coacd_max_faces < 0 or self.warp_steps < 0:
            raise InputModelError("coacd_max_faces and warp_steps must be non-negative")
        if self.warp_profile not in {"auto", "3.8.1", "4.x"}:
            raise InputModelError("warp_profile must be auto, 3.8.1 or 4.x")
        if self.smoke_cases is not None:
            if not self.smoke_cases or not all(isinstance(c, str) for c in self.smoke_cases):
                raise InputModelError("Select one or more smoke case IDs.")
            self.smoke_cases = tuple(c.strip().upper() for c in self.smoke_cases)
            if self.target == TargetEngine.MUJOCO and any(
                c in ("S5", "S5_MJWARP_LOAD") for c in self.smoke_cases
            ):
                raise InputModelError("S5 requires --target mjwarp.")
        if (self.require_warp or self.warp_steps) and (
            not self.run_smoke or self.target != TargetEngine.MJWARP
        ):
            raise InputModelError("Warp verification requires smoke tests and target mjwarp")
        if (
            (self.require_warp or self.warp_steps)
            and self.smoke_cases
            and not any(c.upper() in ("S5", "S5_MJWARP_LOAD") for c in self.smoke_cases)
        ):
            raise InputModelError("Warp verification requires S5 in the selected cases")


@dataclass(slots=True)
class Finding:
    """Single deterministic rule finding."""

    rule_id: str
    sub_id: str
    severity: Severity
    action: FixAction
    element: str
    message: str
    before: Any = None
    after: Any = None
    opt_in: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize finding into JSON-compatible dictionary."""
        return {
            "rule_id": self.rule_id,
            "sub_id": self.sub_id,
            "severity": self.severity.value,
            "action": self.action.value,
            "element": self.element,
            "message": self.message,
            "before": self.before,
            "after": self.after,
            "opt_in": self.opt_in,
        }


@dataclass(slots=True)
class SmokeCaseResult:
    """Result of one headless physics smoke test case."""

    case_id: str
    name: str
    passed: bool
    skipped: bool = False
    duration_s: float = 0.0
    reason: str = ""
    metrics: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize smoke case result into JSON-compatible dictionary."""
        return asdict(self)


@dataclass(slots=True)
class SmokeSuiteResult:
    """Aggregated results for a smoke test run (S1-S5)."""

    cases: list[SmokeCaseResult] = field(default_factory=list)
    total_duration_s: float = 0.0

    @property
    def passed(self) -> int:
        """Number of executed (non-skipped) cases that passed."""
        return sum(1 for c in self.cases if c.passed and not c.skipped)

    @property
    def executed(self) -> int:
        """Number of non-skipped cases that actually ran."""
        return sum(1 for c in self.cases if not c.skipped)

    @property
    def total(self) -> int:
        """Total number of scheduled cases."""
        return len(self.cases)

    @property
    def all_passed(self) -> bool:
        """Optional skips do not count as passes. An empty run cannot succeed."""
        return self.executed > 0 and all(
            c.passed or (c.skipped and c.metrics.get("optional", False)) for c in self.cases
        )

    def get_case(self, case_id: str) -> SmokeCaseResult | None:
        """Return case result by case_id, or None."""
        for case in self.cases:
            if case.case_id == case_id:
                return case
        return None

    def to_dict(self) -> dict[str, Any]:
        """Serialize suite result into JSON-compatible dictionary."""
        return {
            "passed": self.passed,
            "executed": self.executed,
            "total": self.total,
            "skipped": self.total - self.executed,
            "all_passed": self.all_passed,
            "total_duration_s": round(self.total_duration_s, 4),
            "cases": [c.to_dict() for c in self.cases],
        }


@dataclass(slots=True)
class SmokeDelta:
    """Before/after smoke comparison and regression summary."""

    passed_before: int = 0
    passed_after: int = 0
    newly_passed: list[str] = field(default_factory=list)
    regressions: list[str] = field(default_factory=list)
    metric_deltas: dict[str, dict[str, Any]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize smoke delta into JSON-compatible dictionary."""
        return {
            "passed_before": self.passed_before,
            "passed_after": self.passed_after,
            "newly_passed": list(self.newly_passed),
            "regressions": list(self.regressions),
            "metric_deltas": self.metric_deltas,
        }


@dataclass(slots=True)
class InputMetadata:
    """Metadata describing the input model file."""

    path: str
    format: ModelFormat
    sha256: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize input metadata."""
        return {
            "path": self.path,
            "format": self.format.value,
            "sha256": self.sha256,
        }


@dataclass(slots=True)
class OutputArtifacts:
    """Paths of generated output artifacts (None when not produced)."""

    fixed_xml: str | None = None
    meshes_dir: str | None = None
    diff_patch: str | None = None
    report_json: str | None = None
    report_md: str | None = None

    def to_dict(self) -> dict[str, str | None]:
        """Serialize output artifact paths."""
        return asdict(self)


@dataclass(slots=True)
class ReportSummary:
    """Top-level rollup metrics for quick consumption by humans and Coding Agents."""

    status: str
    errors: int
    warnings: int
    fixes_applied: int
    smoke_before_passed: int | None
    smoke_after_passed: int | None
    regressions: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize report summary."""
        return asdict(self)


@dataclass(slots=True)
class DoctorReport:
    """Complete structured report for inspect, fix and smoke."""

    schema_version: str
    tool_version: str
    timestamp_utc: str
    command: str
    target: TargetEngine
    input: InputMetadata
    outputs: OutputArtifacts
    summary: ReportSummary
    findings: list[Finding]
    smoke_before: SmokeSuiteResult | None
    smoke_after: SmokeSuiteResult | None
    smoke_delta: SmokeDelta | None
    exit_code: ExitCode
    verification: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize complete report for inspect, fix and smoke."""
        smoke_obj: dict[str, Any] = {}
        if self.smoke_before is not None:
            smoke_obj["before"] = self.smoke_before.to_dict()
        if self.smoke_after is not None:
            smoke_obj["after"] = self.smoke_after.to_dict()
        if self.smoke_delta is not None:
            smoke_obj["delta"] = self.smoke_delta.to_dict()

        return {
            "schema_version": self.schema_version,
            "tool_version": self.tool_version,
            "timestamp_utc": self.timestamp_utc,
            "command": self.command,
            "target": self.target.value,
            "input": self.input.to_dict(),
            "outputs": self.outputs.to_dict(),
            "summary": self.summary.to_dict(),
            "findings": [f.to_dict() for f in self.findings],
            "smoke": smoke_obj,
            "exit_code": int(self.exit_code),
            "verification": self.verification,
        }
