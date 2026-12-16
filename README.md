# mjcf-doctor

**Find out why your robot model fails in MuJoCo and how a change affects its motion.**

`mjcf-doctor` checks URDF and MJCF files from the command line. Save reports as Markdown or JSON.

- `inspect` flags invalid inertia, reversed limits, overlaps and MuJoCo Warp compatibility issues.
- `smoke` runs short simulations to catch drift and unstable motion.
- `fix` applies experimental repairs to a copy for review.
- `compare` measures how two versions move under the same conditions.

[Quick start](#quick-start) · [Check your model](#check-your-model) · [Warp checks](#diagnose-a-warp-load-failure) · 0.3.0 preview · Python 3.12+ · [Apache-2.0](LICENSE)

## Both models pass. One barely moves.

After we added damping and armature to all six joints of the [SO-101](https://github.com/TheRobotStudio/SO-ARM100/tree/141aea7bcac2744d92998e30268c413202a56f96/Simulation/SO101), `mjcf-doctor compare` measured **99.9% less gripper rotation** under the same torque.

![SO-101 gripper in MuJoCo. Before adding damping and armature, the jaw opens 21.618 degrees. After the edit it opens only 0.021 degrees.](docs/preview/so101-gripper.gif)

| SO-101 | Before | After |
| --- | ---: | ---: |
| CPU checks | 4/4 passed | 4/4 passed |
| Jaw rotation | 21.618° | 0.021° |

Both runs applied 0.001 N·m for 100 ms with gravity off. The four checks alone can’t tell you which response matches the real gripper. Verify the joint parameters before training.

[Motion report](docs/preview/compare.md) · [Run the example](#run-the-so-101-example) · [Render the GIFs](docs/preview/so101.md#render-the-replays)

<details>
<summary>Full arm with and without a contact exclusion</summary>

![SO-101 arm in MuJoCo. Before the contact exclusion the arm swings below its base. After the exclusion it moves much less.](docs/preview/so101-contact.gif)

Here gravity is on and no joint torque is applied. The imported URDF passed 1/4 checks. A copy passed 4/4 after excluding contact between the base and shoulder. The gripper frames were **54.56 cm apart** at 72 ms. Check the collision geometry before accepting this edit.

[Full-arm test, reports and model credits](docs/preview/so101.md)

</details>

## Quick start

Run these commands from the repository root with [uv](https://docs.astral.sh/uv/). The broken arm is included. You can try it without downloading robot assets or installing Warp.

```sh
uv sync --locked --python 3.12
uv run --locked mjcf-doctor inspect \
  tests/fixtures/broken_arm.urdf \
  --target mujoco --no-smoke \
  --md out/arm.md
```

**Expect exit code 1.** The example deliberately reverses the limits of `joint1` and gives `link1` zero mass. Here are the first four lines from the terminal.

```text
broken_arm.urdf    FAIL    inspect / mujoco    exit 1
  Rules    3 unresolved errors, 2 warnings, edits 0
  Smoke checks    NOT RUN
  ERROR   R5.4  joint.joint1    Inverted range [1.5, -1.5]. Review and enable limits [-1.5, 1.5].  [--apply limits]
```

Open `out/arm.md` to see all findings. `inspect` leaves the input unchanged. Here `--no-smoke` skips the simulations but still checks compilation. [Review a candidate repair](#review-an-experimental-repair) or try the working rotor below.

```sh
uv run --locked mjcf-doctor inspect \
  examples/rotor.xml --target mujoco
```

The rotor should pass all four CPU checks and exit 0.

## Check your model

Replace the example paths with your own URDF or MJCF files. Use `inspect` for a report, `smoke` for simulation checks or `compare` to review a change.

```sh
uv run --locked mjcf-doctor inspect robot.urdf --target mujoco --md out/inspect.md
uv run --locked mjcf-doctor smoke robot.xml --target mujoco --cases S1,S2,S3,S4
uv run --locked mjcf-doctor compare old.xml new.xml --strict --json out/diff.json
```

For URDF assets referenced as `package://my_robot/...`, add `--package-path my_robot=/path/to/my_robot` to the inspection command.

<details>
<summary>Which checks run, how to require Warp and when to use strict mode</summary>

- `inspect` runs rules and smoke checks. `--no-smoke` still checks compilation. Add `--verbose` to see informational entries. `--strict` also fails on rule warnings.
- `smoke` runs the selected simulations without repair rules. S1 checks compilation and the initial state. S2 measures zero-gravity drift. S3 checks five seconds under gravity. S4 samples joint poses individually. S2–S4 disable actuation.
- `--target mujoco` selects CPU MuJoCo. The default `mjwarp` adds Warp rules to `inspect` and `fix` and schedules S5 in the default suite. `--warp-profile` selects static checks only. `--require-warp` requires an actual CPU load. `--warp-steps N` additionally requires N CPU steps. Keep `--extra warp` on each `uv run` that needs the backend.
- `compare` checks selected compiled properties, observed contact pairs and synchronized movement. It starts both models at the first model's default pose with actuation disabled. Repeat `--effort JOINT=VALUE` for hinge torques in N·m or slide forces in N. Add `--strict` to fail on a detected difference or incomplete comparison. Name joints, bodies, sites and geoms for reliable matching.
- `--json PATH` and `--md PATH` save reports for `inspect`, `smoke` and `compare`. Use a separate directory for reports. Paths and model names may appear in the files.

</details>

## Run the SO-101 example

Use [uv](https://docs.astral.sh/uv/) and Git from the repository root to fetch the pinned model.

```sh
uv sync --locked --python 3.12
uv run --locked python benchmarks/fetch.py --only so101_urdf
model=benchmarks/downloads/so_arm100/Simulation/SO101/so101_new_calib.urdf
xml=so101_new_calib_fixed.xml
```

The [inspection report](docs/preview/inspect.md) found an overlap between the base and shoulder. Both copies below exclude that contact pair for this experiment. The second also changes joint dynamics. The experimental `fix` command leaves the source untouched.

```sh
uv run --locked mjcf-doctor fix "$model" --target mujoco \
  --apply contacts -o out/contacts
uv run --locked mjcf-doctor fix "$model" --target mujoco \
  --apply contacts --apply dynamics -o out/dynamics
uv run --locked mjcf-doctor compare "out/contacts/$xml" "out/dynamics/$xml" \
  --zero-gravity --effort gripper=0.001 --seconds 0.1 --md out/compare.md
```

The last lines of `compare` show the joint displacement in radians.

```text
Matched simulation    0.1 s, 50 steps
Peak body position difference    0.00354937 m (gripper_frame_link)
Peak joint rotation difference    0.376935 rad
Peak joint translation difference    0 m
gripper displacement    0.37730576 -> 0.00037111784 rad (-99.9% magnitude)
```

The CLI reports numerical results. The separate [replay script](docs/preview/replay_so101.py) uses MuJoCo and FFmpeg to render the two slow-motion GIFs.

## Diagnose a Warp load failure

This bundled example needs no external robot files. Both commands run without a GPU or Warp installation.

```sh
uv run --locked mjcf-doctor smoke tests/fixtures/broken_mjwarp.xml --target mujoco
uv run --locked mjcf-doctor inspect tests/fixtures/broken_mjwarp.xml \
  --target mjwarp --strict --json out/warp.json --md out/warp.md
```

**Expect the inspection to fail.** Without Warp installed, the summary starts like this.

```text
broken_mjwarp.xml    FAIL    inspect / mjwarp    exit 1
  Rules    3 unresolved errors, 2 warnings, edits 0
  Model MuJoCo CPU    4/4 passed
  Model Warp CPU    SKIPPED    0 steps    mujoco_warp not installed. Warp not verified.
```

The [sample inspection report](docs/preview/warp.md) identifies the PGS solver (`R6.1`), disabled midphase and enabled override (`R6.7`). These are static checks. With the optional Warp 4.1.0 backend installed, the actual CPU loader rejects PGS and the command exits 3.

To try just the three proposed setting changes and exercise the result on **CPU**, run the following in a fresh output directory. The first Warp run can take time to compile kernels.

```sh
uv run --locked --extra warp mjcf-doctor fix tests/fixtures/broken_mjwarp.xml \
  --target mjwarp --apply warp --require-warp -o out/warp-candidate
uv run --locked --extra warp mjcf-doctor smoke out/warp-candidate/broken_mjwarp_fixed.xml \
  --target mjwarp --cases S5 --warp-steps 10 --json out/steps.json
```

Check the remaining friction warnings. A successful CPU load or step run leaves GPU execution, task performance and physical fidelity unverified.

## Review an experimental repair

Start with the [broken arm inspection](#quick-start). For this fixture, allow the tool to correct reversed limits, estimate invalid inertial data and exclude eligible contacts on a copy.

```sh
uv run --locked mjcf-doctor fix tests/fixtures/broken_arm.urdf \
  --target mujoco --apply limits --apply inertia --apply contacts -o out/arm
```

After repair, `joint1` is bounded to [−1.5, 1.5] rad and the continuous `joint2` stays unlimited. A model that failed to compile has no valid motion baseline. Use a known-good reference and check estimates against the design.

| Approval | Candidate change |
| --- | --- |
| No flags | Normalize nonzero joint axes and preserve continuous-joint semantics during import |
| `--apply limits` or `--apply topology` | Restore reversed limits or convert an eligible empty wrapper to a frame |
| `--apply inertia` | Estimate invalid masses or project invalid inertia tensors |
| `--apply contacts` | Exclude eligible overlapping adjacent body pairs across **all** poses |
| `--apply dynamics` | Add generic armature and damping values to non-free joints |
| `--apply warp` | Adjust selected engine options for the chosen version profile |
| `--apply margins` or `--apply friction` | Change selected contact margins or active friction coefficients |
| `--convex-decomp` | Try CoACD collision mesh splitting, which may be expensive |

Read `report.md`, `report.json` and `diff.patch` together. Export must pass XML reload and selected compiled-property checks. Unresolved blocking findings prevent export. A reloaded file can still fail smoke tests. Keep `meshes/` beside the XML. URDF imports can omit unsupported visual meshes such as DAE with a warning.

## Use the result in CI

| Exit | Meaning |
| ---: | --- |
| 0 | No blocking failure for the selected checks. Review may still be required. |
| 1 | Unresolved rule errors, strict inspection warnings or a strict comparison difference |
| 2 | Invalid input, arguments or missing assets |
| 3 | Failed simulation, regression or unavailable required check |
| 4 | Unexpected internal error |

Check `summary.status` for `pass`, `review` or `fail`. For diagnostics, read `verification` and per-case `passed`, `skipped` and `reason`. A skipped check contributes zero passes. A missing optional backend can coexist with successful CPU tests. In CI, request the backend explicitly if your deployment requires it.

See [how the checks work](docs/ARCHITECTURE.md) for thresholds, Python examples, limitations and benchmark results. The [MCP playbook](SKILL.md) covers the four local tools. [Contributing](CONTRIBUTING.md) explains how to run the tests and report a reproducible issue. See the [changelog](CHANGELOG.md) before upgrading.

## License

The project uses the [Apache License, Version 2.0](LICENSE). Section 3 contains the patent grant. The SO-101 replays use [TheRobotStudio’s Apache-2.0 model](docs/preview/so101.md#model-and-rendering-credits). External models are downloaded separately and retain their upstream licenses.
