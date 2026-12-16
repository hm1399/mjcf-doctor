# Contributing with a coding agent

Use Python 3.12 or later. Start with `uv sync --locked --python 3.12`. Keep changes focused and review the working tree before editing.

## Model integrity

- Preserve source files. Resolve URDF resources with the XML parser. Use MuJoCo's `MjSpec` API for changes after import.
- Compile copies. Verify exported XML on disk before reporting success. Do not use the original input as a fallback for a failed export.
- Keep dynamics, inertial estimates, contact exclusions, limit changes and mesh decomposition opt-in. Document the assumptions behind every new rule.
- Distinguish a suggestion, an applied change, an unavailable check and a failed check in the CLI, JSON, Markdown and MCP responses.
- For numerical changes, test a physical quantity or an independently calculated reference as well as the exit code. Keep a test for the unchanged default.

## Checks

Run `uv run --locked ruff check .`, `uv run --locked ruff format --check .` and `uv run --locked pytest -m "unit or smoke"`. Use the optional Warp environment for changes to S5. State which versions and devices actually ran.

External benchmark data stays under `benchmarks/downloads/`. Keep third-party models, local paths, logs, reports and machine-specific guidance out of contributions. See [CONTRIBUTING.md](CONTRIBUTING.md) for release checks.
