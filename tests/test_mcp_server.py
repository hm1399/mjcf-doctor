"""Unit tests for the stdlib stdio MCP server (mjcf-doctor-mcp)."""

from __future__ import annotations

import io
import json
import subprocess
import sys
from pathlib import Path

import pytest

from mjcf_doctor.mcp_server import (
    JSONRPC_INVALID_PARAMS,
    JSONRPC_METHOD_NOT_FOUND,
    JSONRPC_PARSE_ERROR,
    MjcfDoctorMcpServer,
    compact_report_payload,
)
from mjcf_doctor.pipeline import fix_model
from mjcf_doctor.types import Finding, FixAction, Severity


def _rpc(method: str, params: dict | None = None, req_id: int | None = 1) -> dict:
    msg: dict = {"jsonrpc": "2.0", "method": method}
    if req_id is not None:
        msg["id"] = req_id
    if params is not None:
        msg["params"] = params
    return msg


@pytest.mark.unit
def test_mcp_handshake_ping_and_tools_list() -> None:
    srv = MjcfDoctorMcpServer()
    init_resp = srv.handle_request(_rpc("initialize", {"protocolVersion": "2024-11-05"}, req_id=1))
    assert init_resp is not None
    assert init_resp["result"]["protocolVersion"] == "2024-11-05"
    assert init_resp["result"]["serverInfo"]["name"] == "mjcf-doctor"

    future = srv.handle_request(
        _rpc("initialize", {"protocolVersion": "unknown-future-version"}, req_id=8)
    )
    assert future["result"]["protocolVersion"] == "2025-06-18"
    # Notifications produce no reply
    assert srv.handle_request(_rpc("notifications/initialized", req_id=None)) is None

    ping_resp = srv.handle_request(_rpc("ping", req_id=2))
    assert ping_resp == {"jsonrpc": "2.0", "id": 2, "result": {}}

    list_resp = srv.handle_request(_rpc("tools/list", req_id=3))
    assert list_resp is not None
    names = [t["name"] for t in list_resp["result"]["tools"]]
    assert names == ["mjcf_inspect", "mjcf_fix", "mjcf_smoke", "mjcf_compare"]

    # Unknown method -> -32601
    bad = srv.handle_request(_rpc("resources/list", req_id=4))
    assert bad is not None and bad["error"]["code"] == JSONRPC_METHOD_NOT_FOUND


@pytest.mark.unit
def test_mcp_tools_call_inspect_fix_smoke_and_allowed_root(
    fixtures_dir: Path, tmp_path: Path
) -> None:
    # Copy fixture inside tmp_path so --allowed-root confines both input and output
    ws = tmp_path / "workspace"
    ws.mkdir()
    model_copy = ws / "broken_mjwarp.xml"
    model_copy.write_text(
        (fixtures_dir / "broken_mjwarp.xml").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    out_dir = ws / "out"

    srv = MjcfDoctorMcpServer(allowed_roots=[ws])

    # 1. mjcf_inspect inside allowed root
    r_insp = srv.handle_request(
        _rpc(
            "tools/call",
            {
                "name": "mjcf_inspect",
                "arguments": {"input_path": str(model_copy), "run_smoke": False},
            },
            req_id=10,
        )
    )
    assert r_insp is not None
    assert r_insp["result"]["isError"] is True
    payload_insp = r_insp["result"]["structuredContent"]
    assert payload_insp["command"] == "inspect"
    assert payload_insp["findings_total"] >= 5

    # 2. mjcf_fix requires explicit out_dir
    r_no_out = srv.handle_request(
        _rpc(
            "tools/call",
            {"name": "mjcf_fix", "arguments": {"input_path": str(model_copy)}},
            req_id=11,
        )
    )
    assert r_no_out is not None and r_no_out["error"]["code"] == JSONRPC_INVALID_PARAMS

    # 3. Path outside --allowed-root is rejected with -32602
    r_escape = srv.handle_request(
        _rpc(
            "tools/call",
            {
                "name": "mjcf_fix",
                "arguments": {
                    "input_path": str(model_copy),
                    "out_dir": str(tmp_path / "outside_dir"),
                },
            },
            req_id=12,
        )
    )
    assert r_escape is not None and r_escape["error"]["code"] == JSONRPC_INVALID_PARAMS

    # Legacy contact margins must be approved independently of engine flags.
    blocked = srv.handle_request(
        _rpc(
            "tools/call",
            {
                "name": "mjcf_fix",
                "arguments": {
                    "input_path": str(model_copy),
                    "out_dir": str(ws / "blocked"),
                    "run_smoke": False,
                    "warp_profile": "3.8.1",
                    "apply": ["warp"],
                },
            },
            req_id=120,
        )
    )
    assert blocked["result"]["isError"]
    draft = blocked["result"]["structuredContent"]
    assert draft["outputs"]["fixed_xml"] is None and draft["exit_code"] == 1
    assert any(
        f["sub_id"] == "R6.6" and f["opt_in"] == "--apply margins" for f in draft["findings"]
    )
    # 4. mjcf_fix inside allowed root succeeds
    r_fix = srv.handle_request(
        _rpc(
            "tools/call",
            {
                "name": "mjcf_fix",
                "arguments": {
                    "input_path": str(model_copy),
                    "out_dir": str(out_dir),
                    "run_smoke": True,
                    "apply": ["warp", "margins"],
                },
            },
            req_id=13,
        )
    )
    assert r_fix is not None
    payload_fix = r_fix["result"]["structuredContent"]
    assert payload_fix["exit_code"] == 0
    assert Path(payload_fix["outputs"]["fixed_xml"]).is_file()
    cases = payload_fix["smoke"]["after"]["cases"]
    assert len(cases) == 5
    assert all(c["passed"] and not c["skipped"] for c in cases[:4])
    assert payload_fix["summary"]["smoke_after_passed"] == 4 + int(not cases[-1]["skipped"])

    # 5. mjcf_smoke on fixed output
    r_smoke = srv.handle_request(
        _rpc(
            "tools/call",
            {
                "name": "mjcf_smoke",
                "arguments": {
                    "input_path": payload_fix["outputs"]["fixed_xml"],
                    "cases": ["S1", "S2", "S5"],
                },
            },
            req_id=14,
        )
    )
    assert r_smoke is not None
    payload_smoke = r_smoke["result"]["structuredContent"]
    assert payload_smoke["exit_code"] == 0
    suite = payload_smoke["smoke"]["before"]
    assert suite["passed"] == 2 + int(not suite["cases"][-1]["skipped"])


@pytest.mark.unit
def test_mcp_findings_truncation_and_stream_parse_error(fixtures_dir: Path, tmp_path: Path) -> None:
    report = fix_model(
        fixtures_dir / "broken_mjwarp.xml",
        out_dir=tmp_path / "trunc",
    )
    # Pad findings past 100 to verify bounded payload truncation
    extra = [
        Finding(
            rule_id="R6_MJWARP_COMPAT",
            sub_id="R6.10",
            severity=Severity.WARNING,
            action=FixAction.FIXED,
            element=f"geom.g{i}",
            message="clamped",
        )
        for i in range(120)
    ]
    report.findings.extend(extra)
    compact = compact_report_payload(report, max_findings=100)
    assert len(compact["findings"]) == 100
    assert compact["findings_total"] == len(report.findings)
    assert compact["findings_truncated"] is True

    # Invalid JSON over stdio produces JSON-RPC parse error -32700 without crashing server
    stdin = io.StringIO("{not valid json\n" + json.dumps(_rpc("ping", req_id=99)) + "\n")
    stdout = io.StringIO()
    srv = MjcfDoctorMcpServer()
    assert srv.serve_streams(stdin, stdout) == 0
    lines = [json.loads(line) for line in stdout.getvalue().strip().splitlines()]
    assert lines[0]["error"]["code"] == JSONRPC_PARSE_ERROR
    assert lines[1] == {"jsonrpc": "2.0", "id": 99, "result": {}}


@pytest.mark.unit
def test_mcp_stdio_subprocess_roundtrip() -> None:
    req_lines = (
        json.dumps(_rpc("initialize", {"protocolVersion": "2024-11-05"}, req_id=1))
        + "\n"
        + json.dumps(_rpc("notifications/initialized", req_id=None))
        + "\n"
        + json.dumps(_rpc("tools/list", req_id=2))
        + "\n"
    )
    proc = subprocess.run(
        [sys.executable, "-m", "mjcf_doctor.mcp_server"],
        input=req_lines,
        text=True,
        capture_output=True,
        timeout=15,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    responses = [json.loads(line) for line in proc.stdout.strip().splitlines()]
    assert len(responses) == 2
    assert responses[0]["id"] == 1
    assert responses[1]["id"] == 2
    assert len(responses[1]["result"]["tools"]) == 4
