# mjcf-doctor Health Report (`inspect`)

- **Status** `FAIL` (exit code `1`)
- **Input** `tests/fixtures/broken_mjwarp.xml` (`mjcf`)
- **Target** `mjwarp`
- **Findings** 0 fixed · 2 warnings · 3 unresolved errors
- **Model** 4/4 passed, 1 skipped

**MuJoCo** 4.1.0 · **Warp** not_verified · **GPU** not tested
No changes applied. Suggested values are proposals.

## Outputs
- **JSON Report** `out/warp.json`
- **Markdown Report** `out/warp.md`

## Headless Physics Smoke Tests
| Case | Status | Duration (s) | Details |
| :--- | :---: | :---: | :--- |
| `S1_COMPILE_LOAD` | PASS | 0.003 | OK |
| `S2_ZERO_GRAVITY` | PASS | 0.006 | OK |
| `S3_RESTING_5S` | PASS | 0.034 | OK |
| `S4_JOINT_SWEEP` | PASS | 0.005 | OK |
| `S5_MJWARP_LOAD` | SKIP | 0.000 | mujoco_warp not installed. Warp not verified. |

## Rule Findings
| Rule | Sub | Severity | Action | Element | Message | Opt-in |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `R6_MJWARP_COMPAT` | `R6.1` | error | `error` | `option.solver` | PGS solver is unsupported in mujoco_warp. Suggested value: NEWTON. | --apply warp |
| `R6_MJWARP_COMPAT` | `R6.7` | error | `error` | `option.disableflags` | Unsupported Warp flags ['MIDPHASE']. Review before clearing. | --apply warp |
| `R6_MJWARP_COMPAT` | `R6.7` | error | `error` | `option.enableflags` | Unsupported Warp flags ['OVERRIDE']. Review before clearing. | --apply warp |
| `R6_MJWARP_COMPAT` | `R6.10` | warning | `warn` | `geom.floor.friction` | Geom 'floor' active friction < 1e-05 (NaN risk on float32 GPU). Suggested value: [1e-05, 0.0, 0.0]. | --apply friction |
| `R6_MJWARP_COMPAT` | `R6.10` | warning | `warn` | `geom.g_box_a.friction` | Geom 'g_box_a' active friction < 1e-05 (NaN risk on float32 GPU). Suggested value: [1e-05, 0.005, 0.0001]. | --apply friction |
| `R4_JOINT_DYNAMICS` | `R4.1` | info | `info` | `joint.j_a` | Optional stabilization for 'j_a' (armature 0.0 -> 0.01, damping 0.0 -> 0.1). Check against the actuator and transmission. | --apply dynamics |
| `R4_JOINT_DYNAMICS` | `R4.1` | info | `info` | `joint.j_b` | Optional stabilization for 'j_b' (armature 0.0 -> 0.01, damping 0.0 -> 0.1). Check against the actuator and transmission. | --apply dynamics |
| `R6_MJWARP_COMPAT` | `R6.10` | info | `info` | `option.tolerance` | Warp raises the tolerance internally for float32. Source preserved. |  |
