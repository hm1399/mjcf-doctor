"""Rule protocol and shared execution context for mjcf-doctor rules."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import mujoco

from mjcf_doctor.loader import LoadedModel
from mjcf_doctor.types import Change, Finding, FixConfig, TargetEngine


@dataclass(slots=True)
class RuleContext:
    """Mutable context passed through the deterministic rule pipeline."""

    loaded: LoadedModel
    spec: mujoco.MjSpec
    config: FixConfig
    apply_fixes: bool = True
    out_dir: Path | None = None
    generated_meshes: list[Path] = field(default_factory=list)

    def allows(self, change: Change) -> bool:
        return self.apply_fixes and change in self.config.apply


class Rule(Protocol):
    """Protocol implemented by every deterministic lint/fix rule."""

    rule_id: str
    name: str
    targets: frozenset[TargetEngine]

    def run(self, ctx: RuleContext) -> list[Finding]:
        """Inspect (and optionally mutate) ctx.spec and return deterministic findings."""
        ...
