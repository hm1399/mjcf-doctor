"""JSON-RPC tools over stdio without an additional MCP SDK."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import IO, Any

from mjcf_doctor.compare import compare_models
from mjcf_doctor.pipeline import TOOL_VERSION, fix_model, inspect_model, run_smoke
from mjcf_doctor.report.json_report import json_safe
from mjcf_doctor.smoke import normalize_case_ids
from mjcf_doctor.types import Change, DoctorReport, FixConfig, InputModelError, TargetEngine

MCP_PROTOCOL_VERSION = "2025-06-18"
SUPPORTED_PROTOCOLS = ("2024-11-05", "2025-03-26", MCP_PROTOCOL_VERSION)
MAX_FINDINGS_IN_PAYLOAD = 100

JSONRPC_PARSE_ERROR = -32700
JSONRPC_INVALID_REQUEST = -32600
JSONRPC_METHOD_NOT_FOUND = -32601
JSONRPC_INVALID_PARAMS = -32602
JSONRPC_INTERNAL_ERROR = -32603


class McpParamError(Exception):
    """Raised when MCP tool arguments fail schema or path-confinement validation."""


TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "mjcf_inspect",
        "description": (
            "Read-only deterministic audit and headless physics smoke test for a URDF or MJCF "
            "robot model. Never mutates input files."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "input_path": {
                    "type": "string",
                    "description": "Path to input .urdf or .xml robot model.",
                },
                "target": {
                    "type": "string",
                    "enum": ["mjwarp", "mujoco"],
                    "default": "mjwarp",
                    "description": "Compatibility target engine.",
                },
                "package_paths": {
                    "type": "object",
                    "additionalProperties": {"type": "string"},
                    "default": {},
                    "description": "Mapping of ROS package name to local directory path.",
                },
                "run_smoke": {
                    "type": "boolean",
                    "default": True,
                    "description": "Run headless physics smoke tests (S1-S5).",
                },
                "strict": {
                    "type": "boolean",
                    "default": False,
                    "description": "Treat warnings as non-zero exit_code=1.",
                },
            },
            "required": ["input_path"],
            "additionalProperties": False,
        },
    },
    {
        "name": "mjcf_fix",
        "description": (
            "Prepare a candidate MJCF and verify its XML reload. Review warnings and exit_code. "
            "Physics changes require explicit approval."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "input_path": {
                    "type": "string",
                    "description": "Path to input .urdf or .xml robot model.",
                },
                "out_dir": {
                    "type": "string",
                    "description": "Explicit output directory for fixed XML, diff, and reports.",
                },
                "target": {
                    "type": "string",
                    "enum": ["mjwarp", "mujoco"],
                    "default": "mjwarp",
                },
                "package_paths": {
                    "type": "object",
                    "additionalProperties": {"type": "string"},
                    "default": {},
                },
                "convex_decomp": {
                    "type": "boolean",
                    "default": False,
                    "description": (
                        "Run CoACD convex decomposition on non-convex collision meshes "
                        "(default false in MCP to keep latency predictable)."
                    ),
                },
                "coacd_max_faces": {
                    "type": "integer",
                    "minimum": 0,
                    "default": 20000,
                    "description": "Skip CoACD on meshes exceeding this face count (0=unlimited).",
                },
                "default_armature": {
                    "type": "number",
                    "default": 0.01,
                },
                "default_damping": {
                    "type": "number",
                    "default": 0.1,
                },
                "run_smoke": {
                    "type": "boolean",
                    "default": True,
                },
            },
            "required": ["input_path", "out_dir"],
            "additionalProperties": False,
        },
    },
    {
        "name": "mjcf_smoke",
        "description": (
            "Run standalone headless physics smoke tests (S1 compile, S2 zero-gravity, "
            "S3 5s resting, S4 joint sweep, optional S5 mujoco_warp CPU load)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "input_path": {
                    "type": "string",
                    "description": "Path to input .urdf or .xml robot model.",
                },
                "target": {
                    "type": "string",
                    "enum": ["mjwarp", "mujoco"],
                    "default": "mjwarp",
                },
                "cases": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional subset of smoke cases (e.g. ['S1', 'S2', 'S3', 'S4', 'S5']).",
                },
                "package_paths": {
                    "type": "object",
                    "additionalProperties": {"type": "string"},
                    "default": {},
                },
            },
            "required": ["input_path"],
            "additionalProperties": False,
        },
    },
]


for tool in TOOL_DEFINITIONS:
    props = tool["inputSchema"]["properties"]
    props.update(
        {
            "require_warp": {"type": "boolean", "default": False},
            "warp_steps": {"type": "integer", "minimum": 0, "default": 0},
            "warp_profile": {"type": "string", "enum": ["auto", "3.8.1", "4.x"], "default": "auto"},
        }
    )
    if tool["name"] == "mjcf_fix":
        props["apply"] = {
            "type": "array",
            "items": {"type": "string", "enum": [c.value for c in Change]},
            "description": "Explicitly approved change categories. Empty by default.",
        }

TOOL_DEFINITIONS.append(
    {
        "name": "mjcf_compare",
        "description": "Compare two local models with the same initial state and applied forces on CPU.",
        "inputSchema": {
            "type": "object",
            "required": ["input_path", "after_path"],
            "additionalProperties": False,
            "properties": {
                "input_path": {"type": "string"},
                "after_path": {"type": "string"},
                "seconds": {"type": "number", "default": 0.1},
                "zero_gravity": {"type": "boolean", "default": False},
                "strict": {"type": "boolean", "default": False},
                "effort": {"type": "object", "additionalProperties": {"type": "number"}},
                "package_paths": {"type": "object", "additionalProperties": {"type": "string"}},
            },
        },
    }
)


def _check_types(name: str, arguments: dict[str, Any]) -> None:
    definition = next((tool for tool in TOOL_DEFINITIONS if tool["name"] == name), None)
    if not definition:
        raise McpParamError(f"Unknown tool: {name}")
    schema = definition["inputSchema"]
    for key in schema["required"]:
        if key not in arguments:
            raise McpParamError(f"Missing {key}")
    for key, value in arguments.items():
        prop = schema["properties"].get(key)
        if not prop:
            raise McpParamError(f"Unknown argument {key}")
        kinds = {
            "boolean": (bool,),
            "integer": (int,),
            "number": (int, float),
            "object": (dict,),
            "array": (list,),
            "string": (str,),
        }
        if type(value) not in kinds[prop["type"]]:
            raise McpParamError(f"Expected {prop['type']} for {key}")
        if prop["type"] == "number" and not math.isfinite(value):
            raise McpParamError(f"Nonfinite number for {key}")
        if "enum" in prop and value not in prop["enum"]:
            raise McpParamError(f"Invalid {key}")
        if "minimum" in prop and value < prop["minimum"]:
            raise McpParamError(f"Value below minimum for {key}")
        if key == "apply" and any(item not in prop["items"]["enum"] for item in value):
            raise McpParamError("Unknown repair category")
        if key == "cases" and not value:
            raise McpParamError("Select at least one smoke case")


def compact_report_payload(
    report: DoctorReport,
    *,
    max_findings: int = MAX_FINDINGS_IN_PAYLOAD,
) -> dict[str, Any]:
    """Build a bounded, agent-friendly JSON payload without inlining raw XML or diffs."""
    full = json_safe(report.to_dict())
    all_findings: list[dict[str, Any]] = full["findings"]
    total_findings = len(all_findings)
    truncated = total_findings > max_findings
    return {
        "schema_version": full["schema_version"],
        "tool_version": full["tool_version"],
        "command": full["command"],
        "target": full["target"],
        "exit_code": full["exit_code"],
        "input": full["input"],
        "outputs": full["outputs"],
        "summary": full["summary"],
        "smoke": full["smoke"],
        "verification": {
            **full["verification"],
            "bundled_assets": len(full["verification"].get("bundled_assets", [])),
        },
        "findings": all_findings[:max_findings],
        "findings_total": total_findings,
        "findings_truncated": truncated,
    }


def _check_allowed_path(path: Path, allowed_roots: Sequence[Path], label: str) -> Path:
    resolved = path.expanduser().resolve()
    if not allowed_roots:
        return resolved
    for root in allowed_roots:
        if resolved.is_relative_to(root):
            return resolved
    roots_str = ", ".join(str(r) for r in allowed_roots)
    raise McpParamError(f"Path '{label}' ({resolved}) is outside allowed roots [{roots_str}].")


def _parse_package_paths(raw: Any, allowed_roots: Sequence[Path]) -> dict[str, Path]:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise McpParamError("'package_paths' must be an object mapping package names to paths.")
    result: dict[str, Path] = {}
    for k, v in raw.items():
        if not isinstance(k, str) or not isinstance(v, str) or not k.strip() or not v.strip():
            raise McpParamError(
                "Each entry in 'package_paths' must map non-empty string to string."
            )
        result[k.strip()] = _check_allowed_path(
            Path(v.strip()), allowed_roots, f"package_paths.{k}"
        )
    return result


def _parse_target(raw: Any) -> TargetEngine:
    val = "mjwarp" if raw is None else str(raw)
    try:
        return TargetEngine(val)
    except ValueError as exc:
        raise McpParamError(f"Invalid target {val!r}; expected 'mjwarp' or 'mujoco'.") from exc


class MjcfDoctorMcpServer:
    """Stateless JSON-RPC 2.0 stdio MCP server exposing mjcf_inspect, mjcf_fix, and mjcf_smoke."""

    def __init__(self, allowed_roots: Sequence[Path] = ()) -> None:
        self.allowed_roots: tuple[Path, ...] = tuple(
            r.expanduser().resolve() for r in allowed_roots
        )

    def _call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(arguments, dict):
            raise McpParamError("Tool 'arguments' must be a JSON object.")

        _check_types(name, arguments)
        raw_input = arguments.get("input_path")
        if not isinstance(raw_input, str) or not raw_input.strip():
            raise McpParamError("'input_path' is required and must be a non-empty string.")
        input_path = _check_allowed_path(Path(raw_input.strip()), self.allowed_roots, "input_path")
        target = _parse_target(arguments.get("target"))
        package_paths = _parse_package_paths(arguments.get("package_paths"), self.allowed_roots)

        warp = {
            "warp_steps": arguments.get("warp_steps", 0),
            "require_warp": arguments.get("require_warp", False),
            "warp_profile": arguments.get("warp_profile", "auto"),
        }
        if name == "mjcf_compare":
            if not arguments["after_path"].strip():
                raise McpParamError("after_path must not be empty")
            after = _check_allowed_path(
                Path(arguments["after_path"]), self.allowed_roots, "after_path"
            )
            effort = arguments.get("effort", {})
            if any(type(v) not in (int, float) or not math.isfinite(v) for v in effort.values()):
                raise McpParamError("effort requires finite forces")
            result = compare_models(
                input_path,
                after,
                seconds=arguments.get("seconds", 0.1),
                package_paths=package_paths,
                effort=effort,
                zero_gravity=arguments.get("zero_gravity", False),
                strict=arguments.get("strict", False),
            ).to_dict()
            result["changes_truncated"] = len(result["changes"]) > MAX_FINDINGS_IN_PAYLOAD
            result["changes"] = result["changes"][:MAX_FINDINGS_IN_PAYLOAD]
            result["contacts"] = {
                key: {"count": len(items), "pairs": items[:MAX_FINDINGS_IN_PAYLOAD]}
                for key, items in result["contacts"].items()
            }
            return result

        if name == "mjcf_inspect":
            cfg = FixConfig(
                target=target,
                **warp,
                package_paths=package_paths,
                run_smoke=bool(arguments.get("run_smoke", True)),
                strict=bool(arguments.get("strict", False)),
            )
            report = inspect_model(input_path, cfg)
            return compact_report_payload(report)

        if name == "mjcf_fix":
            raw_out = arguments.get("out_dir")
            if not isinstance(raw_out, str) or not raw_out.strip():
                raise McpParamError(
                    "'out_dir' is required for mjcf_fix (explicit output directory)."
                )
            out_dir = _check_allowed_path(Path(raw_out.strip()), self.allowed_roots, "out_dir")
            max_faces = int(arguments.get("coacd_max_faces", 20000))
            if max_faces < 0:
                raise McpParamError("'coacd_max_faces' must be >= 0.")
            cfg = FixConfig(
                target=target,
                **warp,
                package_paths=package_paths,
                convex_decomp=arguments.get("convex_decomp", False),
                apply=frozenset(arguments.get("apply", [])),
                coacd_max_faces=max_faces,
                default_armature=float(arguments.get("default_armature", 0.01)),
                default_damping=float(arguments.get("default_damping", 0.1)),
                run_smoke=bool(arguments.get("run_smoke", True)),
            )
            report = fix_model(input_path, out_dir=out_dir, config=cfg)
            return compact_report_payload(report)

        if name == "mjcf_smoke":
            raw_cases = arguments.get("cases")
            cases: tuple[str, ...] | None = None
            if raw_cases is not None:
                if not isinstance(raw_cases, list) or not all(
                    isinstance(c, str) for c in raw_cases
                ):
                    raise McpParamError("'cases' must be an array of strings.")
                try:
                    cases = normalize_case_ids(raw_cases)
                except ValueError as exc:
                    raise McpParamError(str(exc)) from exc
            cfg = FixConfig(
                target=target,
                **warp,
                package_paths=package_paths,
                smoke_cases=cases,
            )
            report = run_smoke(input_path, cfg)
            return compact_report_payload(report)

        raise McpParamError(f"Unknown tool: {name!r}")

    def handle_request(self, request: Any) -> dict[str, Any] | None:
        """Process one parsed JSON-RPC 2.0 request object and return response (or None for notification)."""
        if not isinstance(request, dict) or request.get("jsonrpc") != "2.0":
            return _error_response(None, JSONRPC_INVALID_REQUEST, "Invalid JSON-RPC 2.0 request.")

        req_id = request.get("id")
        method = request.get("method")
        params = request.get("params") or {}

        if not isinstance(method, str):
            return _error_response(req_id, JSONRPC_INVALID_REQUEST, "Missing method string.")

        # Notifications carry no id and expect no reply
        if method.startswith("notifications/"):
            return None

        if method == "initialize":
            client_proto = (
                params.get("protocolVersion") if isinstance(params, dict) else None
            ) or MCP_PROTOCOL_VERSION
            return _ok_response(
                req_id,
                {
                    "protocolVersion": client_proto
                    if client_proto in SUPPORTED_PROTOCOLS
                    else MCP_PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "mjcf-doctor", "version": TOOL_VERSION},
                },
            )

        if method == "ping":
            return _ok_response(req_id, {})

        if method == "tools/list":
            return _ok_response(req_id, {"tools": TOOL_DEFINITIONS})

        if method == "tools/call":
            if not isinstance(params, dict):
                return _error_response(req_id, JSONRPC_INVALID_PARAMS, "params must be an object.")
            tool_name = params.get("name")
            arguments = params.get("arguments") or {}
            if not isinstance(tool_name, str):
                return _error_response(req_id, JSONRPC_INVALID_PARAMS, "Missing tool 'name'.")
            try:
                payload = self._call_tool(tool_name, arguments)
            except McpParamError as exc:
                return _error_response(req_id, JSONRPC_INVALID_PARAMS, str(exc))
            except InputModelError as exc:
                return _ok_response(
                    req_id,
                    {
                        "isError": True,
                        "content": [
                            {
                                "type": "text",
                                "text": json.dumps(
                                    {"error": "input_error", "exit_code": 2, "message": str(exc)},
                                    ensure_ascii=False,
                                ),
                            }
                        ],
                    },
                )
            except Exception as exc:
                return _error_response(
                    req_id, JSONRPC_INTERNAL_ERROR, f"Internal tool error: {exc}"
                )

            return _ok_response(
                req_id,
                {
                    "isError": payload["exit_code"] != 0,
                    "content": [
                        {
                            "type": "text",
                            "text": json.dumps(payload, ensure_ascii=False),
                        }
                    ],
                    "structuredContent": payload,
                },
            )

        return _error_response(req_id, JSONRPC_METHOD_NOT_FOUND, f"Method not found: {method}")

    def serve_streams(self, stdin: IO[str], stdout: IO[str]) -> int:
        """Run newline-delimited JSON-RPC 2.0 loop over stdin/stdout streams."""
        for raw_line in stdin:
            line = raw_line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
            except json.JSONDecodeError as exc:
                resp: dict[str, Any] | None = _error_response(
                    None, JSONRPC_PARSE_ERROR, f"JSON parse error: {exc}"
                )
            else:
                resp = self.handle_request(req)
            if resp is not None:
                stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
                stdout.flush()
        return 0


def _ok_response(req_id: Any, result: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _error_response(req_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mjcf-doctor-mcp",
        description="Local stdio MCP server for mjcf-doctor. Uses the project dependencies.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {TOOL_VERSION}")
    parser.add_argument(
        "--allowed-root",
        action="append",
        default=[],
        metavar="DIR",
        help="Restrict input_path, after_path, out_dir and package_paths to stay inside DIR (repeatable).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    roots = [Path(p) for p in args.allowed_root]
    server = MjcfDoctorMcpServer(allowed_roots=roots)
    # Reserve the original descriptor for protocol messages only. Native libraries
    # may print directly to fd 1, bypassing Python stdout redirection.
    sys.stdout.flush()
    with os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8") as protocol:
        try:
            os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
            return server.serve_streams(sys.stdin, protocol)
        finally:
            sys.stdout.flush()
            os.dup2(protocol.fileno(), sys.stdout.fileno())


if __name__ == "__main__":
    raise SystemExit(main())
