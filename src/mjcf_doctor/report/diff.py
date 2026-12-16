"""Canonical XML unified diff generator (diff.patch)."""

from __future__ import annotations

import difflib
from pathlib import Path


def generate_xml_diff(
    baseline_xml: str,
    fixed_xml: str,
    from_label: str = "baseline.xml",
    to_label: str = "fixed.xml",
) -> str:
    """Return a unified diff string between baseline and fixed canonical XML."""
    diff_lines = difflib.unified_diff(
        baseline_xml.splitlines(keepends=True),
        fixed_xml.splitlines(keepends=True),
        fromfile=from_label,
        tofile=to_label,
        n=3,
    )
    return "".join(diff_lines)


def write_xml_diff(
    path: Path,
    baseline_xml: str,
    fixed_xml: str,
    from_label: str = "baseline.xml",
    to_label: str = "fixed.xml",
) -> str:
    """Write diff.patch to disk and return its content."""
    patch = generate_xml_diff(baseline_xml, fixed_xml, from_label=from_label, to_label=to_label)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(patch, encoding="utf-8")
    return patch
