# How mjcf-doctor works

## API

The [CLI](../src/mjcf_doctor/cli.py) and [local MCP server](../src/mjcf_doctor/mcp_server.py) call the same Python entry points. Run these examples from a source checkout in the locked environment.

```python
from mjcf_doctor import FixConfig, compare_models, fix_model, inspect_model, run_smoke

path = "examples/rotor.xml"
cpu = FixConfig(target="mujoco")
audit = inspect_model(path, cpu, json_path="out/inspect.json")
smoke = run_smoke(path, cpu)
print(audit.summary.status, smoke.smoke_before.executed)

candidate = fix_model(path, "out/python", FixConfig(target="mujoco", apply={"dynamics"}))
if candidate.outputs.fixed_xml and candidate.verification["reloaded"]:
    diff = compare_models(
        path, candidate.outputs.fixed_xml, zero_gravity=True, effort={"spin": 0.001}
    )
    print(diff.motion["driven"]["spin"])
```

Use `report.to_dict()` for structured data. `InputModelError` covers argument and loading errors. A completed diagnostic can have a nonzero `exit_code`. No result authorizes replacing a model automatically.

## From source to candidate

1. The loader hashes the input file, recognizes the XML root, resolves URDF mesh references and records original joint limits before import. ROS mappings override local package discovery. For URDF it retains static links, preserves supported visuals and drops unsupported visual mesh elements with a warning. Missing files still require attention. Input hashes identify the entry file only.
2. MuJoCo reads a fresh `MjSpec`. Checks compile copies so a failed compile cannot corrupt the working specification. `inspect` and `fix` run the selected baseline simulations before the rules. `smoke` skips the rule pipeline.
3. Rules run in dependency order. Only `fix` permits edits. A proposed `after` value alone does not indicate a change. Read `action`, `opt_in` and the report's candidate path.
4. The exporter collects file-backed meshes, textures, height fields and skins under `meshes/`. It serializes the candidate, reopens a staged file in the destination directory and compares compiled counts, selected joint and contact settings, mass, center of mass and local inertia tensors. It allows numerical XML rounding. It promotes the staged file only after validation. An unresolved blocking error or failed export leaves `outputs.fixed_xml` null.
5. The after suite uses the reloaded specification. By default a change from a passed case to an unsuccessful one is a regression. `diff.patch` compares the canonical pre-edit model with the actual exported XML. If baseline serialization is impossible, the original or preprocessed source is used for the left side. Paths and formatting can change even when the edit count is zero.

Use a fresh output directory per attempt. Read paths from the current report. Earlier files and intermediate assets may be present if a directory is reused. Check portability in the deployment directory, especially with custom plugins or other external resources.

## Rules and their limits

| Order | Rule | Scope |
| ---: | --- | --- |
| 1 | R5 | Free and ball joint constraints, axes, continuous joints, missing or inverted limits. Topology repair only considers a named, empty single-child wrapper. |
| 2 | R2 | Inertial validity. Optional estimates use primitive volumes with density 1,000 kg/m³ or a fallback mass. The inertia projection enforces positivity and the triangle inequality. Supply measured values when available. |
| 3 | R1 | File-backed collision mesh convexity. Default cap of 20,000 faces skips expensive analysis. Optional CoACD splitting freezes inferred inertia and skips cases where preservation is uncertain. |
| 4 | R3 | Overlaps at `qpos0` between named adjacent bodies in one tree. Explicit contact pairs, world and independent trees are protected. An exclusion can remove useful contact elsewhere in the trajectory. |
| 5 | R4 | Optional armature and damping on non-free joints. Generic values can dominate the inertia of a light component. |
| 6 | R6 | Selected Warp solver, flags, sensor, collision and precision checks. `--warp-profile auto` selects installed 3.8.1, 4.x, or a common subset when unavailable or unknown. |

Static rules cover selected known cases. A profile does not install or emulate that version. A real load always uses the installed libraries.

## Smoke checks

S1 is a prerequisite even when omitted from the requested results. S2–S4 use private copies, disable actuation and cap the timestep at 2 ms. They start from the first keyframe named `home`, `default`, `init`, `stand` or `neutral`, falling back to `qpos0`. Limited scalar coordinates are clamped to their ranges. The thresholds are heuristics. Mixed generalized coordinates use their native units.

| Case | What runs | Signals |
| --- | --- | --- |
| S1 | Compile, allocate data and evaluate the initial state | Compilation, finite state, engine warnings, contact count and penetration |
| S2 | At least one simulated second at zero gravity | Absolute generalized speed over 1, acceleration over 1,000, drift over 0.05 or penetration over 0.02 m |
| S3 | At least five simulated seconds with gravity along −Z | Generalized speed over 100, body speed over 20 m/s, displacement over 10 m or penetration over 0.03 m during the final 0.5 s |
| S4 | Sample each non-free joint in isolation and step five times per pose | Absolute generalized acceleration over 5,000 or body speed over 20 m/s. Contacts remain in the measurement. |
| S5 | Load with `mujoco_warp.put_model` on CPU and optionally call `step` | Backend failures, nonfinite state or incorrect elapsed time during requested steps |

For a floating model without a plane, S3 adds a temporary floor below the initial collision bounds. S4 samples unlimited hinges over ±π and unlimited slides over ±0.5 m. Ball joints use up to 0.5 rad on each axis. This is a sample of the configuration space. S4 reports a skip if there are no eligible joints. The pose being swept and the joint with the largest acceleration can differ. Read `peak_swept_joint`, `peak_pose` and `peak_acceleration` together. The latter records the measured joint, unit, sample and rigid contact pairs present. A simultaneous contact may be unrelated. The report separates peak linear and angular accelerations. The numeric cutoff is a screening heuristic for both.

S5 uses one CPU world for step tests. The default load probe executes zero steps. A standalone S5, `--require-warp` or a positive `--warp-steps` fails if the backend is missing. In a mixed suite without those requirements, a missing optional backend produces a skip. No GPU, controller or hardware checks run.

## Comparison

`compare` compiles both inputs, matches named objects and uses the compiled index for unnamed ones. Preserve names across revisions. For selected bodies, joints, geoms, contact pairs, sites, actuators and engine options it compares scalar fields, arrays and compiled mesh digests. Inertias are expressed in body coordinates about the center of mass. Numeric property checks generally use relative tolerance 1e−5 and absolute tolerance 1e−9.

The trajectory starts at the first model's `qpos0` with zero velocity. Both simulators use the first model's effective gravity (including its disable flag) or zero, the same time grid (at most 2 ms) and disabled actuation. A requested effort acts directly on a hinge or slide. The default duration is 0.1 s, with a limit of 50,000 steps. Joint sets and types must match for motion comparison. The report tracks observed geom pairs and peak differences in body position, site position, joint translation and joint angle. Strict mode flags differences above 1e−6 m or rad, property changes, changed contacts, omitted visuals and unavailable motion comparisons.

This short experiment cannot establish equivalence. A model may differ in controller behavior, untested contacts, custom plugins, tendon routing, visual detail or other fields outside these checks. Use task-specific inputs and reference measurements before adopting a change.

## Regression evidence

Seven pinned source models are available through [the benchmark manifest](../benchmarks/manifest.json). With the locked CPU environment on macOS arm64, the following are the expected saved-candidate results for `tests/test_benchmarks.py`. These tests also check a second export and opening a moved folder.

| Models | Explicit test options | S1–S4 |
| --- | --- | --- |
| SO-101, Unitree Go1 | Adjacent contact exclusions | 4/4 each |
| Franka Panda, Unitree Go2, UR5e | Allow eligible CoACD splits | 4/4 each |
| Unitree G1 with hands, Shadow Hand | Default CPU repair policy | 3/4 each |

G1 and Shadow Hand exceed the S4 acceleration threshold during contact in both the original and exported models. Their tests assert that the diagnostic persists and the command exits 3. A green regression suite means the tool reported the expected outcomes. These results do not certify a robot or rule out false positives. See [the test instructions](../CONTRIBUTING.md) to reproduce them.
