# mjcf-doctor Health Report (`fix`)

- **Status** `REVIEW` (exit code `0`)
- **Input** `benchmarks/downloads/so_arm100/Simulation/SO101/so101_new_calib.urdf` (`urdf`)
- **Target** `mujoco`
- **Findings** 1 fixed · 17 warnings · 0 unresolved errors
- **Baseline** 1/4 passed, 0 skipped
- **Saved candidate** 4/4 passed, 0 skipped

**MuJoCo** 4.1.0 · **Warp** not_requested · **GPU** not tested
Candidate reloaded from disk. Review all physical edits.

## Outputs
- **Candidate MJCF** `out/contacts/so101_new_calib_fixed.xml`
- **Bundled assets** `out/contacts/meshes`
- **XML Diff** `out/contacts/diff.patch`
- **JSON Report** `out/contacts/report.json`
- **Markdown Report** `out/contacts/report.md`

## Headless Physics Smoke Tests
| Case | Before | After | Key Metrics / Reason |
| :--- | :---: | :---: | :--- |
| `S1_COMPILE_LOAD` | PASS | PASS | nbody=9, njnt=6, nv=6, ngeom=34 |
| `S2_ZERO_GRAVITY` | FAIL | PASS | Original (FAIL) max_abs_qvel=563.8354 > 1.0; max_abs_qacc=125403.32 > 1000; max_qpos_drift=5.0257 > 0.05; max_penetration_m=0.05099 > 0.02. Saved (PASS) simulated_s=1, max_abs_qvel=0, max_abs_qacc=0, max_qpos_drift=0 |
| `S3_RESTING_5S` | FAIL | PASS | Original (FAIL) peak_abs_qvel=401.91 > 100.0; peak_body_linvel_mps=63.49 > 20.0; end_window_max_penetration_m=0.04671 > 0.03. Saved (PASS) simulated_s=5, initial_penetration_m=0, peak_abs_qvel=57.1628, peak_body_linvel_mps=5.624 |
| `S4_JOINT_SWEEP` | FAIL | PASS | Original (FAIL) max_abs_qacc=91076.22 > 5000 at gripper (rad/s^2) while sweeping wrist_roll at -1.5027255555555556; peak_body_linvel_mps=40.59 > 20.0. Saved (PASS) swept_joints=6, max_abs_qacc=1779.01, max_contact_qacc=1779.01, peak_swept_joint=elbow_flex |

- **S4_JOINT_SWEEP** Self-contact penetration observed during sweep on joints: ['elbow_flex']

- **Newly Passed** S2_ZERO_GRAVITY, S3_RESTING_5S, S4_JOINT_SWEEP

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
| `R4_JOINT_DYNAMICS` | `R4.1` | info | `info` | `joint.shoulder_pan` | Optional stabilization for 'shoulder_pan' (armature 0.0 -> 0.01, damping 0.0 -> 0.1). Check against the actuator and transmission. | --apply dynamics |
| `R4_JOINT_DYNAMICS` | `R4.1` | info | `info` | `joint.shoulder_lift` | Optional stabilization for 'shoulder_lift' (armature 0.0 -> 0.01, damping 0.0 -> 0.1). Check against the actuator and transmission. | --apply dynamics |
| `R4_JOINT_DYNAMICS` | `R4.1` | info | `info` | `joint.elbow_flex` | Optional stabilization for 'elbow_flex' (armature 0.0 -> 0.01, damping 0.0 -> 0.1). Check against the actuator and transmission. | --apply dynamics |
| `R4_JOINT_DYNAMICS` | `R4.1` | info | `info` | `joint.wrist_flex` | Optional stabilization for 'wrist_flex' (armature 0.0 -> 0.01, damping 0.0 -> 0.1). Check against the actuator and transmission. | --apply dynamics |
| `R4_JOINT_DYNAMICS` | `R4.1` | info | `info` | `joint.wrist_roll` | Optional stabilization for 'wrist_roll' (armature 0.0 -> 0.01, damping 0.0 -> 0.1). Check against the actuator and transmission. | --apply dynamics |
| `R4_JOINT_DYNAMICS` | `R4.1` | info | `info` | `joint.gripper` | Optional stabilization for 'gripper' (armature 0.0 -> 0.01, damping 0.0 -> 0.1). Check against the actuator and transmission. | --apply dynamics |
| `R3_ADJACENT_COLLISION` | `R3.1` | warning | `fixed` | `contact.exclude[base_link,shoulder_link]` | Adjacent bodies ('base_link', 'shoulder_link') penetrate at qpos0 (dist=-0.02638 m). Excluded this body pair. | --apply contacts |
