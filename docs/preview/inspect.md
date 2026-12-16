# mjcf-doctor Health Report (`inspect`)

- **Status** `FAIL` (exit code `3`)
- **Input** `benchmarks/downloads/so_arm100/Simulation/SO101/so101_new_calib.urdf` (`urdf`)
- **Target** `mujoco`
- **Findings** 0 fixed · 18 warnings · 0 unresolved errors
- **Model** 1/4 passed, 0 skipped

**MuJoCo** 4.1.0 · **Warp** not_requested · **GPU** not tested
No changes applied. Suggested values are proposals.

## Outputs
- **JSON Report** `out/inspect.json`
- **Markdown Report** `out/inspect.md`

## Headless Physics Smoke Tests
| Case | Status | Duration (s) | Details |
| :--- | :---: | :---: | :--- |
| `S1_COMPILE_LOAD` | PASS | 0.024 | OK |
| `S2_ZERO_GRAVITY` | FAIL | 0.053 | max_abs_qvel=563.8354 > 1.0; max_abs_qacc=125403.32 > 1000; max_qpos_drift=5.0257 > 0.05; max_penetration_m=0.05099 > 0.02 |
| `S3_RESTING_5S` | FAIL | 0.283 | peak_abs_qvel=401.91 > 100.0; peak_body_linvel_mps=63.49 > 20.0; end_window_max_penetration_m=0.04671 > 0.03 |
| `S4_JOINT_SWEEP` | FAIL | 0.049 | max_abs_qacc=91076.22 > 5000 at gripper (rad/s^2) while sweeping wrist_roll at -1.5027255555555556; peak_body_linvel_mps=40.59 > 20.0 |

- **S4_JOINT_SWEEP** Self-contact penetration observed during sweep on joints: ['shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll', 'gripper']

## Rule Findings
| Rule | Sub | Severity | Action | Element | Message | Opt-in |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `R1_CONVEX_DECOMP` | `R1.2` | warning | `skipped` | `geom.base_link:base_motor_holder_so101_v1` | Skipped convexity analysis and splitting above 20000 faces. |  |
| `R1_CONVEX_DECOMP` | `R1.1` | warning | `warn` | `geom.base_link:base_so101_v2` | Non-convex collision mesh 'base_so101_v2'. Check whether a convex hull is sufficient. | --convex-decomp |
| `R1_CONVEX_DECOMP` | `R1.1` | warning | `warn` | `geom.base_link:sts3215_03a_v1` | Non-convex collision mesh 'sts3215_03a_v1'. Check whether a convex hull is sufficient. | --convex-decomp |
| `R1_CONVEX_DECOMP` | `R1.1` | warning | `warn` | `geom.base_link:waveshare_mounting_plate_so101_v2` | Non-convex collision mesh 'waveshare_mounting_plate_so101_v2'. Check whether a convex hull is sufficient. | --convex-decomp |
| `R1_CONVEX_DECOMP` | `R1.1` | warning | `warn` | `geom.shoulder_link:sts3215_03a_v1` | Non-convex collision mesh 'sts3215_03a_v1'. Check whether a convex hull is sufficient. | --convex-decomp |
| `R1_CONVEX_DECOMP` | `R1.2` | warning | `skipped` | `geom.shoulder_link:motor_holder_so101_base_v1` | Skipped convexity analysis and splitting above 20000 faces. |  |
| `R1_CONVEX_DECOMP` | `R1.1` | warning | `warn` | `geom.shoulder_link:rotation_pitch_so101_v1` | Non-convex collision mesh 'rotation_pitch_so101_v1'. Check whether a convex hull is sufficient. | --convex-decomp |
| `R1_CONVEX_DECOMP` | `R1.1` | warning | `warn` | `geom.upper_arm_link:sts3215_03a_v1` | Non-convex collision mesh 'sts3215_03a_v1'. Check whether a convex hull is sufficient. | --convex-decomp |
| `R1_CONVEX_DECOMP` | `R1.2` | warning | `skipped` | `geom.upper_arm_link:upper_arm_so101_v1` | Skipped convexity analysis and splitting above 20000 faces. |  |
| `R1_CONVEX_DECOMP` | `R1.2` | warning | `skipped` | `geom.lower_arm_link:under_arm_so101_v1` | Skipped convexity analysis and splitting above 20000 faces. |  |
| `R1_CONVEX_DECOMP` | `R1.2` | warning | `skipped` | `geom.lower_arm_link:motor_holder_so101_wrist_v1` | Skipped convexity analysis and splitting above 20000 faces. |  |
| `R1_CONVEX_DECOMP` | `R1.1` | warning | `warn` | `geom.lower_arm_link:sts3215_03a_v1` | Non-convex collision mesh 'sts3215_03a_v1'. Check whether a convex hull is sufficient. | --convex-decomp |
| `R1_CONVEX_DECOMP` | `R1.1` | warning | `warn` | `geom.wrist_link:sts3215_03a_no_horn_v1` | Non-convex collision mesh 'sts3215_03a_no_horn_v1'. Check whether a convex hull is sufficient. | --convex-decomp |
| `R1_CONVEX_DECOMP` | `R1.2` | warning | `skipped` | `geom.wrist_link:wrist_roll_pitch_so101_v2` | Skipped convexity analysis and splitting above 20000 faces. |  |
| `R1_CONVEX_DECOMP` | `R1.1` | warning | `warn` | `geom.gripper_link:sts3215_03a_v1` | Non-convex collision mesh 'sts3215_03a_v1'. Check whether a convex hull is sufficient. | --convex-decomp |
| `R1_CONVEX_DECOMP` | `R1.2` | warning | `skipped` | `geom.gripper_link:wrist_roll_follower_so101_v1` | Skipped convexity analysis and splitting above 20000 faces. |  |
| `R1_CONVEX_DECOMP` | `R1.2` | warning | `skipped` | `geom.moving_jaw_so101_v1_link:moving_jaw_so101_v1` | Skipped convexity analysis and splitting above 20000 faces. |  |
| `R3_ADJACENT_COLLISION` | `R3.1` | warning | `warn` | `contact.exclude[base_link,shoulder_link]` | Adjacent bodies ('base_link', 'shoulder_link') penetrate at qpos0 (dist=-0.02638 m). Check whether contact is intentional before excluding this pair. | --apply contacts |
| `R4_JOINT_DYNAMICS` | `R4.1` | info | `info` | `joint.shoulder_pan` | Optional stabilization for 'shoulder_pan' (armature 0.0 -> 0.01, damping 0.0 -> 0.1). Check against the actuator and transmission. | --apply dynamics |
| `R4_JOINT_DYNAMICS` | `R4.1` | info | `info` | `joint.shoulder_lift` | Optional stabilization for 'shoulder_lift' (armature 0.0 -> 0.01, damping 0.0 -> 0.1). Check against the actuator and transmission. | --apply dynamics |
| `R4_JOINT_DYNAMICS` | `R4.1` | info | `info` | `joint.elbow_flex` | Optional stabilization for 'elbow_flex' (armature 0.0 -> 0.01, damping 0.0 -> 0.1). Check against the actuator and transmission. | --apply dynamics |
| `R4_JOINT_DYNAMICS` | `R4.1` | info | `info` | `joint.wrist_flex` | Optional stabilization for 'wrist_flex' (armature 0.0 -> 0.01, damping 0.0 -> 0.1). Check against the actuator and transmission. | --apply dynamics |
| `R4_JOINT_DYNAMICS` | `R4.1` | info | `info` | `joint.wrist_roll` | Optional stabilization for 'wrist_roll' (armature 0.0 -> 0.01, damping 0.0 -> 0.1). Check against the actuator and transmission. | --apply dynamics |
| `R4_JOINT_DYNAMICS` | `R4.1` | info | `info` | `joint.gripper` | Optional stabilization for 'gripper' (armature 0.0 -> 0.01, damping 0.0 -> 0.1). Check against the actuator and transmission. | --apply dynamics |
