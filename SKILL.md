---
name: mjcf-doctor
description: Diagnose local URDF or MJCF models, run headless MuJoCo checks, compare revisions and prepare a candidate only for approved changes.
---

# Working with a robot model

## Start read-only

1. Identify the source file, local ROS package mappings, simulation target and any known-good reference. Keep the input and all its assets intact. Use local models from a trusted source.
2. Run `mjcf_inspect`. Set `target` to `mujoco` for ordinary CPU work or `mjwarp` for Warp compatibility. Match `warp_profile` to the intended backend when it differs from the installed version. State which profile ran.
3. Summarize blocking findings by rule ID, element, value and reason. Separate proposals from applied changes. If `findings_truncated` is true, use the CLI with `--json` to get the full set.
4. Report actual coverage. Read `smoke.before.cases`, `verification.warp`, versions and step counts. A skipped case provides no verification. A CPU load alone does not measure dynamics or CUDA execution.

## Choose the next check

- For compilation failures, start with source assets, joint types, limits, mass and inertia. Ask for source values when the intended design is unclear.
- For a Warp-only failure, examine R6 and request `mjcf_smoke` with `cases: ["S5"]`. Use `warp_steps` for a finite-state CPU run. Do not infer GPU support from this result.
- For a revision review, call `mjcf_compare` with `input_path` and `after_path`. When the user supplies a test effort, pass `effort` as an object keyed by shared hinge or slide names. Read `changes`, `contacts` and `motion`. Explain any skipped alignment, omitted visuals or truncated data.

## Prepare a candidate only when requested

Use `mjcf_fix` with a fresh `out_dir`. Default `apply` is empty and `convex_decomp` is false. Request approval for each relevant category unless the user already authorized it. Options include `limits`, `topology`, `inertia`, `contacts`, `dynamics`, `warp`, `margins` and `friction`. Each category applies to all matching elements. Explain which elements it affects and why. Keep convex decomposition separate.

Read `outputs.fixed_xml` and `verification.reloaded`. If either is absent or false, there is no verified candidate from this run. Check `smoke.after` and `smoke.delta.regressions`, the diff, the bundled assets and any remaining warnings. Compare with a trusted reference when available. For an uncompilable source explain why a motion comparison is unavailable.

Never replace the user's model or adopt a candidate solely because the command returned zero. Return a concise assessment, the changes, verification limits and the paths to relevant artifacts. Review local paths before sharing a report.

## Local MCP setup

Install the project first. After `uv sync --locked` in the source tree, an example stdio client configuration is

```json
{
  "mcpServers": {
    "mjcf-doctor": {
      "command": "/absolute/path/to/mjcf-doctor/.venv/bin/mjcf-doctor-mcp",
      "args": ["--allowed-root", "/absolute/path/to/models"]
    }
  }
}
```

Replace the paths with local ones. Repeat `--allowed-root` as needed for explicit input, output and package directories. Model files may refer to additional resources. Use trusted models and a suitable execution environment.

The four tools share the Python package and require its numerical dependencies. The stdio adapter uses the Python standard library without an additional MCP SDK. `tools/list` exposes the argument schemas. Inspect `isError`, `structuredContent` and the text response. A tool error can carry a diagnostic report.
