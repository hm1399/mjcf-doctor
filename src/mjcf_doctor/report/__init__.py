"""Diff, JSON, and Markdown report generation utilities."""

from __future__ import annotations

from mjcf_doctor.report.diff import generate_xml_diff, write_xml_diff
from mjcf_doctor.report.json_report import render_json_report, write_json_report
from mjcf_doctor.report.markdown_report import render_markdown_report, write_markdown_report

__all__ = [
    "generate_xml_diff",
    "render_json_report",
    "render_markdown_report",
    "write_json_report",
    "write_markdown_report",
    "write_xml_diff",
]
