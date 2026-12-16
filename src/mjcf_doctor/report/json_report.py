"""Deterministic JSON report writer for diagnostic reports."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from mjcf_doctor.types import DoctorReport


def json_safe(obj: Any) -> Any:
    """JSON has no NaN or Infinity literals."""
    if isinstance(obj, float) and not math.isfinite(obj):
        return str(obj)
    if isinstance(obj, dict):
        return {k: json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(x) for x in obj]
    return obj


def render_json_report(report: DoctorReport) -> str:
    """Render DoctorReport as deterministic formatted JSON string."""
    return (
        json.dumps(json_safe(report.to_dict()), indent=2, ensure_ascii=False, allow_nan=False)
        + "\n"
    )


def write_json_report(path: Path, report: DoctorReport) -> Path:
    """Write report.json to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_json_report(report), encoding="utf-8")
    return path
